// solve_cpu.cpp - solve a scrambled cube optimally on the CPU (reference implementation).
//
//   solve_cpu "R U2 F' D L B" [--tables DIR] [--heuristic both|corners|edges|s1sym|s1inv]
//
// The argument is the SCRAMBLE: the sequence of moves applied to a solved cube. The tool prints an
// optimal solution (moves that undo it), node counts and timings per IDA* iteration.
// Needs tables/corners.pdb and tables/edge6.pdb (run build_tables first).
// Practical limit on the CPU: scrambles needing about 12 moves or fewer.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include "cube/notation.hpp"
#include "pdb/table_io.hpp"
#include "search/heuristic_s1.hpp"
#include "search/ida_cpu.hpp"
#include "util/timer.hpp"

using namespace cubegpu;

namespace {

template <class Policy>
int run(const PatternTables& tables, const Cube& root, const std::vector<int>& scramble) {
    std::printf("scramble: %s\nheuristic: %s, h(root) = %d\n", moves_to_string(scramble).c_str(),
                Policy::kName, static_cast<int>(Policy::eval(tables, root)));

    const SolveResult result = solve<Policy>(tables, root);
    std::printf("  threshold        nodes   time (ms)   Mnodes/s\n");
    for (const IterationStats& it : result.iterations) {
        const double n = static_cast<double>(it.nodes());
        std::printf("  %9d %12llu %11.2f %10.2f\n", it.threshold,
                    static_cast<unsigned long long>(it.nodes()), it.seconds * 1e3,
                    it.seconds > 0 ? n / it.seconds / 1e6 : 0.0);
    }
    if (!result.found) { std::printf("no solution found\n"); return 1; }

    std::printf("solution (%zu moves): %s\ntotal: %llu nodes in %.2f ms\n", result.moves.size(),
                moves_to_string(result.moves).c_str(),
                static_cast<unsigned long long>(result.total_nodes()), result.seconds * 1e3);
    return equal(apply_moves(root, result.moves), identity()) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string scramble, dir = "tables", heuristic = "both";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tables") == 0 && i + 1 < argc) dir = argv[++i];
        else if (std::strcmp(argv[i], "--heuristic") == 0 && i + 1 < argc) heuristic = argv[++i];
        else if (scramble.empty()) scramble = argv[i];
        else {
            std::fprintf(stderr, "usage: %s \"R U2 F'\" [--tables DIR] [--heuristic both|corners|edges|s1sym|s1inv]\n",
                         argv[0]);
            return 2;
        }
    }
    const auto moves = parse_moves(scramble);
    if (!moves) { std::fprintf(stderr, "cannot parse scramble: %s\n", scramble.c_str()); return 2; }

    const Timer load_timer;
    const auto corners = read_table((std::filesystem::path(dir) / "corners.pdb").string(),
                                    TableKind::Corners, kCornerTableSize);
    // s1sym uses the S1 edge table (edge6_s1.pdb, built by heuristic_lab); the others the original one.
    const bool use_s1 = heuristic == "s1sym" || heuristic == "s1inv";
    const auto edges = read_table((std::filesystem::path(dir) / (use_s1 ? "edge6_s1.pdb" : "edge6.pdb")).string(),
                                  use_s1 ? TableKind::Edge6S1 : TableKind::Edge6, kEdge6TableSize);
    if (!corners || !edges) {
        std::fprintf(stderr, "missing or invalid tables in %s (run ./build_tables)\n", dir.c_str());
        return 1;
    }
    std::printf("tables loaded in %.1f ms\n", load_timer.millis());
    const PatternTables tables{corners->data(), edges->data()};
    const Cube root = apply_moves(identity(), *moves);

    if (heuristic == "both") return run<HeuristicBoth>(tables, root, *moves);
    if (heuristic == "corners") return run<HeuristicCornersOnly>(tables, root, *moves);
    if (heuristic == "edges") return run<HeuristicEdgesOnly>(tables, root, *moves);
    if (heuristic == "s1sym") return run<HeuristicS1Sym>(tables, root, *moves);
    if (heuristic == "s1inv") return run<HeuristicS1Inverse>(tables, root, *moves);
    std::fprintf(stderr, "unknown heuristic '%s' (both|corners|edges|s1sym|s1inv)\n", heuristic.c_str());
    return 2;
}
