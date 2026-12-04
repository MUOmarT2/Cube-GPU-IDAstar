// delta_tables.hpp - "child delta" tables for the S1 + symmetry heuristic: look up the PARENT once and
// decide all of its children from bits, without applying a move or reading a table per child.
//
// For a pattern state s with value h(s), the value of the state reached by move m is h(s) + d, with
// d in {-1, 0, +1} (every move costs 1 in the pattern's state graph). One u64 per table state:
//     bits 0..3          h(s)
//     bits 4+2m, 5+2m    d for move m (m = 0..17): 0 = -1, 1 = 0, 2 = +1
// There is one such table for the corners (88,179,840 entries) and one for S1 (42,577,920 entries).
//
// For a node c, the heuristic of S1Sym is max(corners[c], S1[c], S1[mirror(c)]). The child c*M has
//     corners:  entry(corner_index(c))      at move M
//     S1:       entry(direct index of c)    at move M
//     mirrored: entry(mirrored index of c)  at move mirror_central_move(M)
// because mirror(c*M) = mirror(c) * mirror(M). So three table reads (the same ones for every lane of
// a group) answer "is child m cut?" for all children: child_exceeds(...) == S1Sym::exceeds(child).
//
// The tables are built from the plain byte tables (on the GPU, by a kernel that calls the functions
// below; on the host in the tests).
#pragma once

#include "cube/ranking.hpp"
#include "cube/symmetry.hpp"
#include "search/heuristic_s1.hpp"
#include "search/packed_cube.hpp"

namespace cubegpu {

// The six edges S1 tracks, in the order of their "names" 0..5 (see heuristic_s1.hpp).
// Packed 4 bits per entry because device code cannot index a host constexpr array at run time.
inline constexpr u8 kS1PieceList[6] = {UR, UF, UL, UB, FR, FL};
inline constexpr u64 kS1Pieces = [] {
    u64 r = 0;
    for (int i = 0; i < 6; ++i) r |= static_cast<u64>(kS1PieceList[i]) << (4 * i);
    return r;
}();
CUBEGPU_HD constexpr int s1_piece(int name) { return static_cast<int>(s1::nibble(kS1Pieces, name)); }

// A cube whose S1 index is `index` (untracked edges filled in arbitrarily; corners solved).
CUBEGPU_HD inline Cube unrank_s1(u32 index) {
    Cube c = identity();
    u8 pos[6] = {};
    unrank_arrangement(index / kEdge6FlipCount, 6, kNumEdges, pos);
    const u32 flips = index % kEdge6FlipCount;
    bool slot_taken[kNumEdges] = {};
    bool piece_used[kNumEdges] = {};
    for (int i = 0; i < 6; ++i) {
        c.ep[pos[i]] = static_cast<u8>(s1_piece(i));
        c.eo[pos[i]] = static_cast<u8>((flips >> i) & 1u);
        slot_taken[pos[i]] = true;
        piece_used[s1_piece(i)] = true;
    }
    int slot = 0;
    for (int piece = 0; piece < kNumEdges; ++piece) {
        if (piece_used[piece]) continue;
        while (slot_taken[slot]) ++slot;
        c.ep[slot] = static_cast<u8>(piece);
        c.eo[slot] = 0;
        slot_taken[slot] = true;
    }
    return c;
}

CUBEGPU_HD inline u64 delta_code(int h_child, int h) {  // h_child - h in {-1,0,1}, stored as 0..2
    return static_cast<u64>(h_child - h + 1);
}

// Entry for corner table index `index`. `table` is the byte table, `moves` the 18 move cubes.
CUBEGPU_HD inline u64 corner_delta_entry(const u8* table, const Cube* moves, u32 index) {
    const Cube c = unrank_corners(index);
    const int h = table[index];
    u64 e = static_cast<u64>(h);
    for (int m = 0; m < kNumMoves; ++m)
        e |= delta_code(table[corner_index(apply_move(c, moves[m]))], h) << (4 + 2 * m);
    return e;
}

// Entry for S1 table index `index`.
CUBEGPU_HD inline u64 s1_delta_entry(const u8* table, const Cube* moves, u32 index) {
    const Cube c = unrank_s1(index);
    const int h = table[index];
    u64 e = static_cast<u64>(h);
    for (int m = 0; m < kNumMoves; ++m)
        e |= delta_code(table[s1::edge_indices(apply_move(c, moves[m])).direct], h) << (4 + 2 * m);
    return e;
}

CUBEGPU_HD inline int delta_value(u64 entry) { return static_cast<int>(entry & 15u); }
CUBEGPU_HD inline int delta_step(u64 entry, int move) {
    return static_cast<int>((entry >> (4 + 2 * move)) & 3u) - 1;
}

// The three entries of one node (the same for all children).
struct ParentEntries {
    u64 corners;
    u64 s1;
    u64 s1_mirrored;
};

CUBEGPU_HD inline ParentEntries parent_entries(const PatternTables& t, const Cube& parent) {
    const s1::EdgeIndices e = s1::edge_indices(parent);
    return {t.delta_corners[corner_index(parent)], t.delta_s1[e.direct], t.delta_s1[e.mirrored]};
}

// The same three entries from a packed node (packed_cube.hpp): the indices come from word operations.
CUBEGPU_HD inline ParentEntries parent_entries(const PatternTables& t, const PackedCube& parent) {
    const s1::EdgeIndices e = packed_edge_indices(parent);
    return {t.delta_corners[packed_corner_index(parent)], t.delta_s1[e.direct], t.delta_s1[e.mirrored]};
}

// Exactly HeuristicS1Sym::exceeds(tables, parent * move, budget_child), from the parent's entries.
CUBEGPU_HD inline bool child_exceeds(const ParentEntries& p, int move, int budget_child) {
    if (delta_value(p.corners) + delta_step(p.corners, move) > budget_child) return true;
    if (delta_value(p.s1) + delta_step(p.s1, move) > budget_child) return true;
    return delta_value(p.s1_mirrored) + delta_step(p.s1_mirrored, mirror_central_move(move)) > budget_child;
}

}  // namespace cubegpu
