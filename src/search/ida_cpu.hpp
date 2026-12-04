// ida_cpu.hpp - CPU reference IDA* for optimal solutions (half-turn metric).
//
// Clarity over speed: recursive depth-first search on full cubie states. It exists to define the
// correct answers (solution length, node counts per depth) that the GPU kernel is checked against.
//
// IDA*: for threshold T = h(root), h(root)+1, ... run a depth-first search that cuts every node
// with g + h > T (g = moves made so far). The first T that finds the solved cube gives an optimal
// solution, because h never overestimates.
//
// A node that is not solved needs at least one more move even if h says 0 (h is only a lower
// bound on a relaxation), so the cut uses max(h, 1): this also stops the search from expanding
// past the threshold.
//
// The heuristic is a policy (HeuristicBoth, HeuristicCornersOnly, HeuristicEdgesOnly, see
// heuristic.hpp): solve<Policy>(...). The default is HeuristicBoth. Policies with other table bundles
// (the heuristic lab) use solve<Policy, TheirTables>(...).
#pragma once

#include <vector>

#include "cube/canonical.hpp"
#include "search/heuristic.hpp"
#include "search/limits.hpp"
#include "util/timer.hpp"

namespace cubegpu {

struct IterationStats {
    int threshold = 0;
    u64 nodes_at_depth[kMaxSolveDepth + 1] = {};  // nodes entered, indexed by g
    double seconds = 0.0;                         // wall time of this iteration
    u64 nodes() const {
        u64 total = 0;
        for (u64 n : nodes_at_depth) total += n;
        return total;
    }
};

struct SolveResult {
    bool found = false;
    std::vector<int> moves;                  // optimal solution if found
    std::vector<IterationStats> iterations;  // one entry per threshold tried
    double seconds = 0.0;                    // wall time of the whole solve
    u64 total_nodes() const {
        u64 total = 0;
        for (const auto& it : iterations) total += it.nodes();
        return total;
    }
};

namespace detail {

// Returns true if a solution within `threshold` was found; `path` then holds it.
template <class Policy, class Tables>
bool dfs(const Tables& tables, const Cube& state, int g, int threshold, int last_face,
         std::vector<int>& path, IterationStats& stats) {
    ++stats.nodes_at_depth[g];
    const int h = Policy::eval(tables, state);
    if (h == 0 && equal(state, identity())) return true;
    if (g + (h > 0 ? h : 1) > threshold) return false;

    const u32 mask = allowed_moves(last_face);
    for (int move = 0; move < kNumMoves; ++move) {
        if (!(mask & (1u << move))) continue;
        path.push_back(move);
        if (dfs<Policy, Tables>(tables, apply_move(state, move), g + 1, threshold, next_face(move), path,
                        stats))
            return true;
        path.pop_back();
    }
    return false;
}

}  // namespace detail

// Finds an optimal solution of `root`, or reports found == false if the cube is not a valid
// (reachable) state or no solution exists within max_depth moves.
template <class Policy = HeuristicBoth, class Tables = PatternTables>
SolveResult solve(const Tables& tables, const Cube& root, int max_depth = kMaxSolveDepth) {
    SolveResult result;
    if (!is_valid(root)) return result;

    const Timer total_timer;
    for (int threshold = Policy::eval(tables, root); threshold <= max_depth; ++threshold) {
        result.iterations.emplace_back();
        IterationStats& stats = result.iterations.back();
        stats.threshold = threshold;
        std::vector<int> path;
        const Timer timer;
        const bool found = detail::dfs<Policy, Tables>(tables, root, 0, threshold, kNoFace, path, stats);
        stats.seconds = timer.seconds();
        if (found) {
            result.found = true;
            result.moves = path;
            break;
        }
    }
    result.seconds = total_timer.seconds();
    return result;
}

}  // namespace cubegpu
