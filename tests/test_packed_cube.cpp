// test_packed_cube.cpp - the packed search state (src/search/packed_cube.hpp) against the Cube model.
//
//   1. byte_perm / lookup12 / add_twist on exhaustive or random inputs;
//   2. on random cubes (long random move walks): packed_apply(pack(c), m) == pack(c * m) for all 18
//      moves, packed_corner_index == corner_index, packed_edge_indices == s1::edge_indices;
//   3. a packed cube equals the packed inverse of a move exactly when the cube is that inverse.
#include <cstdio>

#include "check.hpp"
#include "search/packed_cube.hpp"

using namespace cubegpu;

namespace {

u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

bool same(const PackedCube& a, const PackedCube& b) { return packed_equal(a, b); }

}  // namespace

int main() {
    const PackedMoveTable pm = build_packed_moves(kMoves.m);
    u32 seed = 12345;

    // add_twist: every byte value piece | twist << 4 with twist 0..2, every added twist 0..2.
    for (u32 piece = 0; piece < 8; ++piece)
        for (u32 twist = 0; twist < 3; ++twist)
            for (u32 add = 0; add < 3; ++add) {
                const u32 g = (piece | twist << 4) * 0x01010101u, a = (add << 4) * 0x01010101u;
                CHECK(add_twist(g, a) == (piece | ((twist + add) % 3) << 4) * 0x01010101u);
            }

    // lookup12 on random words and tables (slots 0..11, flips 0/1).
    for (int n = 0; n < 20000; ++n) {
        u8 table[12], bytes[4];
        for (auto& t : table) t = static_cast<u8>(lcg(seed) % 12 | (lcg(seed) & 1) << 4);
        u32 t[3] = {}, w = 0, expect = 0;
        for (int i = 0; i < 12; ++i) t[i / 4] |= static_cast<u32>(table[i]) << (8 * (i % 4));
        for (int i = 0; i < 4; ++i) {
            bytes[i] = static_cast<u8>(lcg(seed) % 12 | (lcg(seed) & 1) << 4);
            w |= static_cast<u32>(bytes[i]) << (8 * i);
            expect |= static_cast<u32>(table[bytes[i] & 15] ^ (bytes[i] & 0x10)) << (8 * i);
        }
        CHECK(lookup12(w, t[0], t[1], t[2]) == expect);
    }

    // identity and the moves themselves
    CHECK(same(pack(identity()), pack(identity())));
    for (int m = 0; m < kNumMoves; ++m) {
        CHECK(same(packed_apply(pack(identity()), pm.m[m]), pack(kMoves.m[m])));
        CHECK(same(pm.m[m].cube, pack(kMoves.m[m])));
    }

    // random walks
    Cube c = identity();
    for (int step = 0; step < 60000; ++step) {
        const PackedCube p = pack(c);
        CHECK(packed_corner_index(p) == corner_index(c));
        const s1::EdgeIndices e = s1::edge_indices(c), pe = packed_edge_indices(p);
        CHECK(pe.direct == e.direct);
        CHECK(pe.mirrored == e.mirrored);
        for (int m = 0; m < kNumMoves; ++m) {
            const Cube child = apply_move(c, kMoves.m[m]);
            CHECK(same(packed_apply(p, pm.m[m]), pack(child)));
        }
        // solved test: p == pack(inverse(m)) iff c is the inverse of move m
        const int m = static_cast<int>(lcg(seed) % kNumMoves);
        CHECK(same(p, pm.m[inverse_move(m)].cube) == equal(c, kMoves.m[inverse_move(m)]));
        c = apply_move(c, kMoves.m[lcg(seed) % kNumMoves]);
        if (step % 5000 == 4999) c = apply_move(identity(), kMoves.m[lcg(seed) % kNumMoves]);
    }
    // a cube that IS an inverse move
    for (int m = 0; m < kNumMoves; ++m) CHECK(same(pack(kMoves.m[inverse_move(m)]), pm.m[inverse_move(m)].cube));

    std::printf("packed cube: states, moves and indices agree with the Cube model\n");
    return report();
}
