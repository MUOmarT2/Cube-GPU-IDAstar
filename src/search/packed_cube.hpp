// packed_cube.hpp - a compact cube state made for the child-delta search: moves and table indices
// are computed with a few word-wide operations instead of loops over 20 pieces.
//
// The delta search needs from a node only (a) the corner index, (b) the S1 index and (c) the S1 index
// of the central mirror image (delta_tables.hpp), and it must be able to apply a move. So the state
// keeps exactly the data those indices are made of, in 32-bit words, 4 bytes each:
//
//   c[0], c[1] : corner SLOT s (0..7): byte = piece | twist << 4          (like Cube::cp / co)
//   d[0], d[1] : S1 PIECE n (n = 0..5 = UR UF UL UB FR FL): byte = slot | flip << 4   (n = 0..3 in d[0],
//                n = 4, 5 in the low half of d[1], the upper half is zero)
//   m[0], m[1] : the same for the central mirror image of the cube
//
// Together d and m describe all 12 edges, so the state is complete (pack is injective).
//
// Applying a move (right multiplication, as Cube compose):
//   corners : new slot i takes old slot move.cp[i]  ->  one byte permutation per word (__byte_perm),
//             then the twist is added modulo 3 on all four bytes at once;
//   edges   : a piece that sits in slot s moves to the slot i with move.ep[i] = s, and its flip is
//             toggled by move.eo[i]  ->  a 12-entry byte lookup per word (lookup12). The mirror image
//             uses the table of the mirrored move.
// Everything is a pure __host__ __device__ function; tests/test_packed_cube.cpp checks it against Cube.
#pragma once

#include "cube/ranking.hpp"
#include "cube/symmetry.hpp"
#include "search/heuristic_s1.hpp"

namespace cubegpu {

struct PackedCube {
    u32 c[2];
    u32 d[2];
    u32 m[2];
};

// Bytes of {y:x} picked by the four nibbles of `selector` (nibble j fills result byte j), as the PTX
// prmt instruction does in its default mode; a nibble with bit 3 set yields 0xFF or 0x00 from the sign
// of the selected byte. The host version reproduces that.
CUBEGPU_HD inline u32 byte_perm(u32 x, u32 y, u32 selector) {
#ifdef __CUDA_ARCH__
    u32 r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(selector));
    return r;
#else
    const u64 source = (static_cast<u64>(y) << 32) | x;
    u32 r = 0;
    for (int j = 0; j < 4; ++j) {
        const u32 nibble = (selector >> (4 * j)) & 15u;
        u32 b = static_cast<u32>((source >> (8 * (nibble & 7u))) & 0xFFu);
        if (nibble & 8u) b = (b & 0x80u) ? 0xFFu : 0u;
        r |= b << (8 * j);
    }
    return r;
#endif
}

constexpr u32 kPackedS1Count = 6;

// ------------------------------------------------------------------------------------- pack ---
CUBEGPU_HD inline PackedCube pack(const Cube& cube) {
    u64 corners = 0, direct = 0, mirrored = 0;
CUBEGPU_UNROLL
    for (int slot = 0; slot < kNumCorners; ++slot)
        corners |= static_cast<u64>(cube.cp[slot] | (cube.co[slot] << 4)) << (8 * slot);
CUBEGPU_UNROLL
    for (int slot = 0; slot < kNumEdges; ++slot) {
        const int piece = cube.ep[slot];
        const u32 flip = static_cast<u32>(cube.eo[slot]) << 4;
        const u32 name = s1::nibble(s1::kName, piece);
        if (name < kPackedS1Count) direct |= static_cast<u64>(static_cast<u32>(slot) | flip) << (8 * name);
        // In the mirror image, slot -> opposite(slot) holds piece opposite(piece), same flip.
        const u32 name_m = s1::nibble(s1::kName, static_cast<int>(s1::nibble(s1::kOpposite, piece)));
        if (name_m < kPackedS1Count)
            mirrored |= static_cast<u64>(s1::nibble(s1::kOpposite, slot) | flip) << (8 * name_m);
    }
    PackedCube p{};
    p.c[0] = static_cast<u32>(corners);
    p.c[1] = static_cast<u32>(corners >> 32);
    p.d[0] = static_cast<u32>(direct);
    p.d[1] = static_cast<u32>(direct >> 32);
    p.m[0] = static_cast<u32>(mirrored);
    p.m[1] = static_cast<u32>(mirrored >> 32);
    return p;
}

CUBEGPU_HD inline bool packed_equal(const PackedCube& a, const PackedCube& b) {
    return ((a.c[0] ^ b.c[0]) | (a.c[1] ^ b.c[1]) | (a.d[0] ^ b.d[0]) | (a.d[1] ^ b.d[1]) |
            (a.m[0] ^ b.m[0]) | (a.m[1] ^ b.m[1])) == 0u;
}

// ------------------------------------------------------------------------------------- moves ---
// A move as the constants packed_apply needs, plus the move itself as a packed cube (solved test).
struct PackedMove {
    u32 corner_sel[2];  // byte_perm selectors: nibble j = move.cp[4w + j]
    u32 corner_add[2];  // twist of the move per corner slot, in the twist position of each byte
    u32 edge[3];        // slot s -> (slot after the move) | flip toggle << 4, for s = 0..11, one byte each
    u32 mirror_edge[3]; // the same for the mirrored move (moves the mirror image)
    PackedCube cube;
};

// Table of one move for the edge lookup: byte s = i | move.eo[i] << 4 where move.ep[i] = s.
inline void edge_lookup_table(const Cube& move, u32 (&out)[3]) {
    u8 bytes[kNumEdges] = {};
    for (int i = 0; i < kNumEdges; ++i) bytes[move.ep[i]] = static_cast<u8>(i | (move.eo[i] << 4));
    for (int w = 0; w < 3; ++w)
        out[w] = static_cast<u32>(bytes[4 * w]) | static_cast<u32>(bytes[4 * w + 1]) << 8 |
                 static_cast<u32>(bytes[4 * w + 2]) << 16 | static_cast<u32>(bytes[4 * w + 3]) << 24;
}

// The 18 packed moves. `moves` are the move cubes (kMoves.m).
struct PackedMoveTable {
    PackedMove m[kNumMoves];
};

inline PackedMoveTable build_packed_moves(const Cube* moves) {
    PackedMoveTable t{};
    for (int id = 0; id < kNumMoves; ++id) {
        const Cube& move = moves[id];
        PackedMove& r = t.m[id];
        for (int w = 0; w < 2; ++w) {
            u32 sel = 0, add = 0;
            for (int j = 0; j < 4; ++j) {
                sel |= static_cast<u32>(move.cp[4 * w + j]) << (4 * j);
                add |= static_cast<u32>(move.co[4 * w + j]) << (8 * j + 4);
            }
            r.corner_sel[w] = sel;
            r.corner_add[w] = add;
        }
        edge_lookup_table(move, r.edge);
        edge_lookup_table(moves[mirror_central_move(id)], r.mirror_edge);
        r.cube = pack(move);
    }
    return t;
}

// New twist = (old twist + added twist) mod 3 in all four bytes (byte = piece | twist << 4, twist <= 2
// both, so the sum is <= 4 and nothing carries into the next byte).
CUBEGPU_HD inline u32 add_twist(u32 gathered, u32 add) {
    const u32 sum = gathered + add;
    const u32 at_least_3 = ((sum + 0x10101010u) >> 6) & 0x01010101u;  // bit 6 of (twist + 1) set <=> twist >= 3
    return sum - at_least_3 * 0x30u;
}

// For every byte b of w (slot in the low nibble, flip in bit 4): table[slot] ^ (flip << 4), where the
// 12-byte table is held in t0 (slots 0-3), t1 (4-7), t2 (8-11). A byte_perm picks from 8 bytes and
// reads a nibble with bit 3 set as "sign replicate", so slots 0-7 and 8-11 use two lookups and a mask.
CUBEGPU_HD inline u32 lookup12(u32 w, u32 t0, u32 t1, u32 t2) {
    const u32 slots = w & 0x0F0F0F0Fu;
    const u32 packed = byte_perm(slots | (slots >> 4), 0u, 0x4420u) & 0x7777u;  // 4 nibbles = the 4 slots
    const u32 low = byte_perm(t0, t1, packed);
    const u32 high = byte_perm(t2, 0u, packed);
    const u32 high_bytes = ((slots >> 3) & 0x01010101u) * 0xFFu;  // 0xFF where slot >= 8
    return ((low & ~high_bytes) | (high & high_bytes)) ^ (w & 0x10101010u);
}

CUBEGPU_HD inline PackedCube packed_apply(const PackedCube& p, const PackedMove& mv) {
    PackedCube r;
    r.c[0] = add_twist(byte_perm(p.c[0], p.c[1], mv.corner_sel[0]), mv.corner_add[0]);
    r.c[1] = add_twist(byte_perm(p.c[0], p.c[1], mv.corner_sel[1]), mv.corner_add[1]);
    r.d[0] = lookup12(p.d[0], mv.edge[0], mv.edge[1], mv.edge[2]);
    r.d[1] = lookup12(p.d[1], mv.edge[0], mv.edge[1], mv.edge[2]) & 0xFFFFu;
    r.m[0] = lookup12(p.m[0], mv.mirror_edge[0], mv.mirror_edge[1], mv.mirror_edge[2]);
    r.m[1] = lookup12(p.m[1], mv.mirror_edge[0], mv.mirror_edge[1], mv.mirror_edge[2]) & 0xFFFFu;
    return r;
}

// ------------------------------------------------------------------------------------ indices ---
// Rank of the first `Count` entries (4 bits each) of a sequence of `N` distinct values, entry i taken
// from byte i of w0 (i < 4) or w1: the same digits and radices as rank_arrangement.
template <int Count, int N>
CUBEGPU_HD inline u32 rank_bytes(u32 w0, u32 w1) {
    u32 used = 0, rank = 0;
CUBEGPU_UNROLL
    for (int i = 0; i < Count; ++i) {
        const u32 w = i < 4 ? w0 : w1;
        const u32 x = (w >> (8 * (i & 3))) & 15u;
        const u32 bit = 1u << x;
        const u32 digit = x - popcount32(used & (bit - 1u));
        rank = rank * static_cast<u32>(N - i) + digit;
        used |= bit;
    }
    return rank;
}

// Equal to corner_index(cube).
CUBEGPU_HD inline u32 packed_corner_index(const PackedCube& p) {
    // The last corner's digit is always 0 (radix 1), so seven entries give the rank.
    const u32 perm = rank_bytes<7, kNumCorners>(p.c[0], p.c[1]);
    // twist = sum co[i] 3^i for i = 0..6, with the weights applied by one multiplication per word.
    const u32 t0 = (((p.c[0] >> 4) & 0x03030303u) * 0x0103091Bu) >> 24;  // co0 + 3 co1 + 9 co2 + 27 co3
    const u32 t1 = (((p.c[1] >> 4) & 0x00030303u) * 0x01030900u) >> 24;  // co4 + 3 co5 + 9 co6
    return perm * kCornerTwistCount + t0 + 81u * t1;
}

// S1 index of a pair of words d (or m): placement rank of the six slots, then the six flip bits.
CUBEGPU_HD inline u32 packed_s1_index(u32 w0, u32 w1) {
    const u32 flips0 = (((w0 >> 4) & 0x01010101u) * 0x01020408u) >> 24;  // flip of piece 0..3 -> bits 0..3
    const u32 flips1 = (((w1 >> 4) & 0x00000101u) * 0x01020408u) >> 24;  // flip of piece 4, 5 -> bits 0, 1
    return rank_bytes<6, kNumEdges>(w0, w1) * kEdge6FlipCount + (flips0 | (flips1 << 4));
}

// Equal to s1::edge_indices(cube).
CUBEGPU_HD inline s1::EdgeIndices packed_edge_indices(const PackedCube& p) {
    return {packed_s1_index(p.d[0], p.d[1]), packed_s1_index(p.m[0], p.m[1])};
}

}  // namespace cubegpu
