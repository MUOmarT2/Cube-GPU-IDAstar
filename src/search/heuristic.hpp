// heuristic.hpp - admissible, consistent heuristics from the two pattern databases.
//
// Each table is an exact BFS distance for a relaxation of the puzzle, so it is a lower bound on the
// true distance, and so is the max of several. A "policy" selects which tables are consulted; the
// search code is templated on it, so the choice costs nothing at run time and any combination can be
// measured. Plain 1-byte-per-entry tables for now; packing is a later, separate decision.
#pragma once

#include "cube/ranking.hpp"
#include "search/tail_table.hpp"

namespace cubegpu {

// Every policy offers two functions:
//   eval(tables, cube)              the heuristic value h
//   exceeds(tables, cube, budget)   exactly (h > budget), but may stop at the first lookup that proves
//                                   it. The search only needs to know whether a node is cut, and most
//                                   nodes are, so the later (more expensive) lookups are skipped for them.
// The search uses exceeds(); eval() stays for the reference solver and the tests.

// Non-owning view of the tables (host pointers on the CPU, device pointers in kernels).
struct PatternTables {
    const u8* corners;  // kCornerTableSize entries
    const u8* edge6;    // kEdge6TableSize entries
    // Optional tail table (tail_table.hpp): cubes within tail_depth moves of solved. 0 = not used.
    const TailEntry* tail = nullptr;
    u32 tail_mask = 0;
    int tail_depth = 0;
    // Optional child-delta tables (delta_tables.hpp), S1Sym only; null = not used.
    const u64* delta_corners = nullptr;
    const u64* delta_s1 = nullptr;
};

// True if a node with `budget` moves left is decided by the tail table instead of being expanded.
CUBEGPU_HD inline bool tail_applies(const PatternTables& t, int budget) {
    return t.tail_depth > 0 && budget <= t.tail_depth;
}
// True (and the moves in `info`) iff `c` can be solved in at most `budget` moves, according to the
// tail table. Exact: a miss means no solution within `budget`, provided budget <= tail_depth.
CUBEGPU_HD inline bool tail_solves(const PatternTables& t, const Cube& c, int budget, u32& info) {
    return tail_find(t.tail, t.tail_mask, c, info) && tail_length(info) <= budget;
}

struct HeuristicBoth {
    static constexpr const char* kName = "both";
    CUBEGPU_HD static u8 eval(const PatternTables& t, const Cube& c) {
        const u8 a = t.corners[corner_index(c)];
        const u8 b = t.edge6[edge6_index(c)];
        return a > b ? a : b;
    }
    CUBEGPU_HD static bool exceeds(const PatternTables& t, const Cube& c, int budget) {
        return t.corners[corner_index(c)] > budget || t.edge6[edge6_index(c)] > budget;
    }
};

struct HeuristicCornersOnly {
    static constexpr const char* kName = "corners";
    CUBEGPU_HD static u8 eval(const PatternTables& t, const Cube& c) {
        return t.corners[corner_index(c)];
    }
    CUBEGPU_HD static bool exceeds(const PatternTables& t, const Cube& c, int budget) {
        return t.corners[corner_index(c)] > budget;
    }
};

struct HeuristicEdgesOnly {
    static constexpr const char* kName = "edges";
    CUBEGPU_HD static u8 eval(const PatternTables& t, const Cube& c) {
        return t.edge6[edge6_index(c)];
    }
    CUBEGPU_HD static bool exceeds(const PatternTables& t, const Cube& c, int budget) {
        return t.edge6[edge6_index(c)] > budget;
    }
};

// The default heuristic: max over both tables.
CUBEGPU_HD inline u8 heuristic(const PatternTables& t, const Cube& c) {
    return HeuristicBoth::eval(t, c);
}

}  // namespace cubegpu
