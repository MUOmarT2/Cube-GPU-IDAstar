// corner_builder.hpp - CPU reference builder for the 8-corner pattern database (88,179,840 entries).
#pragma once

#include "pdb/bfs_builder.hpp"

namespace cubegpu {

// table[corner_index(state)] = exact number of moves needed to solve the corners of `state`.
inline std::vector<u8> build_corner_table() {
    const auto step = [](const Cube& c, int move) { return apply_move_corners(c, move); };
    return build_pattern_table(kCornerTableSize, unrank_corners, step, corner_index);
}

}  // namespace cubegpu
