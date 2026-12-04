// hard_cube.hpp - what to do when the optimal search is about to become very expensive.
//
// After an IDA* iteration with threshold N found nothing, the next one is about 12x longer (hours for
// N = 19). ask_to_continue tells the user and asks; fast_fallback answers with the two-phase solver
// (not optimal, milliseconds). Host only; used by tools/solve_gpu.cu.
#pragma once

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "cube/notation.hpp"
#include "search/limits.hpp"
#include "search/two_phase.hpp"
#include "util/timer.hpp"

namespace cubegpu {

// Each extra move multiplies the work of an IDA* iteration by about 11.7 (measured: 12.0, 11.8).
constexpr double kIterationGrowth = 11.7;

inline std::string duration_text(double ms) {
    char buf[64];
    const double s = ms / 1000.0;
    if (s < 90) std::snprintf(buf, sizeof buf, "%.0f s", s);
    else if (s < 5400) std::snprintf(buf, sizeof buf, "%.0f min", s / 60.0);
    else std::snprintf(buf, sizeof buf, "%.1f h", s / 3600.0);
    return buf;
}

// The iteration with threshold `threshold` found nothing: tell the user what comes next and ask.
// Returns true to continue the optimal search.
inline bool ask_to_continue(int threshold, double last_iteration_ms, char answer, std::istream& in) {
    const double estimate_ms = last_iteration_ms * kIterationGrowth;
    std::printf("\nNo solution with at most %d moves.", threshold);
    if (threshold >= kMaxSolveDepth - 1)
        std::printf(" Every cube can be solved in at most %d moves, so this one needs exactly %d.", kMaxSolveDepth, kMaxSolveDepth);
    std::printf("\nThe next iteration (%d moves) is estimated at about %s on this GPU (the last one took %s, each iteration is ~%.1fx longer);\n"
                "it can finish earlier if a solution turns up before the whole tree is searched.\n",
                threshold + 1, duration_text(estimate_ms).c_str(), duration_text(last_iteration_ms).c_str(), kIterationGrowth);
    std::printf("Continue the optimal search? [y/N]  (N: print a fast solution that is not optimal, in about a second) ");
    std::fflush(stdout);
    if (answer == 0) {
        std::string line;
        if (!std::getline(in, line)) { std::printf("(no input) "); line = "n"; }
        answer = line.empty() ? 'n' : line[0];
    } else {
        std::printf("%c (--answer)\n", answer);
    }
    const bool yes = answer == 'y' || answer == 'Y';
    std::printf("%s\n", yes ? "Continuing the optimal search..." : "Using the fast solver.");
    std::fflush(stdout);
    return yes;
}

// Not optimal, but immediate: the two-phase solver (src/search/two_phase.hpp).
inline int fast_fallback(const Cube& root, int searched_up_to) {
    const Timer timer;
    const std::vector<int> moves = two_phase::solve(root, two_phase::Options{300.0, 30});
    const bool ok = equal(apply_moves(root, moves), identity());
    std::printf("\nfast solution (%zu moves, NOT guaranteed optimal; the optimal length is at least %d): %s\n"
                "found in %.0f ms (including building its small pruning tables and 0.3 s of looking for a shorter solution)\nsolution check: %s\n",
                moves.size(), searched_up_to + 1, moves_to_string(moves).c_str(), timer.millis(), ok ? "solves the cube" : "DOES NOT solve the cube");
    return ok ? 0 : 1;
}

}  // namespace cubegpu
