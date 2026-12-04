// solve_fast.cpp - solve a scramble FAST but not optimally (two-phase algorithm), CPU only, no tables.
//
//   solve_fast "R U2 F' D L B" [--ms N]
//
// Prints a solution that is usually 20 to 24 moves long, found in well under a second. --ms is the time
// spent looking for a shorter solution after the first one (default 300).
#include <cstdio>
#include <cstdlib>
#include <string>

#include "cube/notation.hpp"
#include "search/two_phase.hpp"
#include "util/timer.hpp"

using namespace cubegpu;

int main(int argc, char** argv) {
    std::string scramble;
    two_phase::Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--ms" && i + 1 < argc) options.time_budget_ms = std::atof(argv[++i]);
        else if (scramble.empty() && arg[0] != '-') scramble = arg;
        else { std::fprintf(stderr, "usage: %s \"R U2 F'\" [--ms N]\n", argv[0]); return 2; }
    }
    const auto moves = parse_moves(scramble);
    if (!moves) { std::fprintf(stderr, "cannot parse scramble: %s\n", scramble.c_str()); return 2; }
    const Cube root = apply_moves(identity(), *moves);
    const Timer timer;
    const std::vector<int> solution = two_phase::solve(root, options);
    const bool ok = equal(apply_moves(root, solution), identity());
    std::printf("scramble: %s\nsolution (%zu moves, not guaranteed optimal): %s\nfound in %.0f ms; solution check: %s\n",
                moves_to_string(*moves).c_str(), solution.size(), moves_to_string(solution).c_str(), timer.millis(),
                ok ? "solves the cube" : "DOES NOT solve the cube");
    return ok ? 0 : 1;
}
