// types.hpp - plain data types shared by the CPU and GPU search code.
#pragma once

#include "cube/cube.hpp"
#include "search/limits.hpp"

// Last-level shortcut. A node with budget 1 (one move left) has children with budget 0, and a child
// with budget 0 survives only if it IS the solved cube. So the children are not evaluated: the
// parent is compared with the inverse of each allowed move instead (parent * move == identity iff
// parent == inverse(move)). The nodes are still counted, so complete iterations report the same
// node counts as before. -DCUBEGPU_LAST_LEVEL_SHORTCUT=0 switches it off (for comparisons).
#ifndef CUBEGPU_LAST_LEVEL_SHORTCUT
#define CUBEGPU_LAST_LEVEL_SHORTCUT 1
#endif
namespace cubegpu {
inline constexpr bool kLastLevelShortcut = CUBEGPU_LAST_LEVEL_SHORTCUT != 0;
}  // namespace cubegpu

namespace cubegpu {

// A search node handed from the CPU frontier generator to a GPU thread. The moves that led here
// are packed 5 bits each (move ids are 0..17) into `prefix`, so the full solution can be rebuilt.
// (kMaxSplitDepth = 12 in limits.hpp: 12 * 5 = 60 bits fit in a u64)
constexpr int kMovePackBits = 5;

struct WorkItem {
    Cube state;
    u64 prefix;
    u8 g;          // number of moves already made
    u8 last_face;  // automaton state (kNoFace at the root)
};

struct SolutionPath {
    int length;
    u8 moves[kMaxSolveDepth];
};

// The path (first item.g moves) stored in the prefix of an item.
CUBEGPU_HD inline SolutionPath path_of(const WorkItem& item) {
    SolutionPath p{};
    p.length = item.g;
    for (int i = 0; i < item.g; ++i)
        p.moves[i] = static_cast<u8>((item.prefix >> (kMovePackBits * i)) & 31u);
    return p;
}

// Node counters. `count(g)` is called once per node entered, with g = its depth.
struct TotalCounter {
    u64 total = 0;
    CUBEGPU_HD void count(int) { ++total; }
};

struct DepthCounter {
    u64 total = 0;
    u64 per_depth[kMaxSolveDepth + 1] = {};
    CUBEGPU_HD void count(int g) {
        ++total;
        ++per_depth[g];
    }
};

// Stop predicates for the search loop (polled every few thousand nodes).
struct NeverStop {
    CUBEGPU_HD bool operator()() const { return false; }
};

}  // namespace cubegpu
