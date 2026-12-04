// edge_set.hpp - pattern tables for any set of six edges (generalises the fixed UR UF UL UB DR DF set).
//
// A set is described by a naming of the 12 edge pieces: the six tracked pieces are renamed 0..5 and
// the others 6..11. A cube is "relabelled" (piece names replaced, slots and flips untouched) and then
// indexed with the existing 6-edge index. Moves act on slots, so they commute with relabelling; the
// BFS therefore runs on ordinary cubes with the set's own solved state.
#pragma once

#include <vector>

#include "cube/ranking.hpp"
#include "pdb/bfs_builder.hpp"

namespace cubegpu {

struct EdgeSet {
    u8 name[kNumEdges];      // name[piece]: 0..5 for tracked pieces, 6..11 for the others
    u8 piece_of[kNumEdges];  // inverse of name
};

constexpr EdgeSet make_edge_set(const u8 (&tracked)[6]) {
    EdgeSet s{};
    bool is_tracked[kNumEdges] = {};
    for (int i = 0; i < 6; ++i) {
        s.name[tracked[i]] = static_cast<u8>(i);
        is_tracked[tracked[i]] = true;
    }
    int next = 6;
    for (int p = 0; p < kNumEdges; ++p)
        if (!is_tracked[p]) s.name[p] = static_cast<u8>(next++);
    for (int p = 0; p < kNumEdges; ++p) s.piece_of[s.name[p]] = static_cast<u8>(p);
    return s;
}

// The four sets used by the heuristic lab.
inline constexpr EdgeSet kSetS0  = make_edge_set({UR, UF, UL, UB, DR, DF});   // the current table
inline constexpr EdgeSet kSetS0c = make_edge_set({DL, DB, FR, FL, BL, BR});   // complement of S0
inline constexpr EdgeSet kSetS1  = make_edge_set({UR, UF, UL, UB, FR, FL});   // sigma(S1) == complement
inline constexpr EdgeSet kSetS1c = make_edge_set({DR, DF, DL, DB, BL, BR});   // complement of S1

CUBEGPU_HD constexpr Cube relabel_edges(const Cube& c, const EdgeSet& s) {
    Cube r = c;
    for (int slot = 0; slot < kNumEdges; ++slot) r.ep[slot] = s.name[c.ep[slot]];
    return r;
}

CUBEGPU_HD inline u32 edge_set_index(const Cube& c, const EdgeSet& s) {
    return edge6_index(relabel_edges(c, s));
}

CUBEGPU_HD inline Cube unrank_edge_set(u32 index, const EdgeSet& s) {
    Cube r = unrank_edges6(index);
    for (int slot = 0; slot < kNumEdges; ++slot) r.ep[slot] = s.piece_of[r.ep[slot]];
    return r;
}

// CPU reference BFS for the table of set `s` (1 byte per entry, kEdge6TableSize entries).
inline std::vector<u8> build_edge_set_table(const EdgeSet& s) {
    const auto unrank = [&s](u32 i) { return unrank_edge_set(i, s); };
    const auto step = [](const Cube& c, int move) { return apply_move_edges(c, move); };
    const auto index = [&s](const Cube& c) { return edge_set_index(c, s); };
    return build_pattern_table(kEdge6TableSize, unrank, step, index);
}

}  // namespace cubegpu
