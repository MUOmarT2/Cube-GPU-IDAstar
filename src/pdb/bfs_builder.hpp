// bfs_builder.hpp - generic breadth-first builder for pattern databases.
//
// A pattern is described by three pure functions:
//   unrank : table index -> Cube      (pieces outside the pattern are don't-care)
//   step   : (Cube, move) -> Cube     (applies a move; may skip untracked pieces)
//   index  : Cube -> table index
// BFS starts at the solved state; each state first reached at depth d gets value d. Since moves
// are reversible, that is the minimum number of moves needed to solve the pattern, i.e. an
// admissible and consistent heuristic.
//
// Storage is 1 byte per entry while building (no packing, no read-modify-write hazards).
#pragma once

#include <vector>

#include "cube/ranking.hpp"

namespace cubegpu {

constexpr u8 kUnvisited = 0xFF;

template <class Unrank, class Step, class Index>
std::vector<u8> build_pattern_table(u32 table_size, const Unrank& unrank, const Step& step,
                                    const Index& index_of) {
    std::vector<u8> table(table_size, kUnvisited);

    std::vector<u32> frontier{index_of(identity())};
    std::vector<u32> next;
    table[frontier[0]] = 0;

    for (u8 depth = 0; !frontier.empty(); ++depth) {
        next.clear();
        for (const u32 index : frontier) {
            const Cube state = unrank(index);
            for (int move = 0; move < kNumMoves; ++move) {
                const u32 child = index_of(step(state, move));
                if (table[child] == kUnvisited) {
                    table[child] = static_cast<u8>(depth + 1);
                    next.push_back(child);
                }
            }
        }
        frontier.swap(next);
    }
    return table;
}

// histogram[d] = number of table entries with value d (unvisited entries are ignored).
inline std::vector<u64> depth_histogram(const std::vector<u8>& table) {
    std::vector<u64> histogram;
    for (const u8 value : table) {
        if (value == kUnvisited) continue;
        if (value >= histogram.size()) histogram.resize(value + 1, 0);
        ++histogram[value];
    }
    return histogram;
}

}  // namespace cubegpu
