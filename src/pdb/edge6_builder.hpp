// edge6_builder.hpp - CPU reference builder for the 6-edge pattern database (42,577,920 entries).
// Tracked pieces: UR UF UL UB DR DF (edge pieces 0..5), see ranking.hpp.
#pragma once

#include "pdb/bfs_builder.hpp"

namespace cubegpu {

// table[edge6_index(state)] = exact number of moves needed to solve the six tracked edges.
inline std::vector<u8> build_edge6_table() {
    const auto step = [](const Cube& c, int move) { return apply_move_edges(c, move); };
    return build_pattern_table(kEdge6TableSize, unrank_edges6, step, edge6_index);
}

}  // namespace cubegpu
