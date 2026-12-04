// test_ida_cpu.cpp - checks the CPU reference IDA* against ground truth.
//
//   test_ida_cpu [TABLES_DIR]      (default ./tables; run build_tables first)
//
// 1. Optimality: for sampled states at known BFS depth <= 5, the solution length equals that depth.
// 2. Validity: for random 10-move scrambles, the returned solution really solves the cube and is
//    no longer than the scramble and no shorter than the heuristic of the root.
// 3. Edge cases: solved cube, an unreachable (invalid) cube.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "check.hpp"
#include "cube/notation.hpp"
#include "pdb/table_io.hpp"
#include "search/ida_cpu.hpp"

using namespace cubegpu;

namespace {

u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

std::string key_of(const Cube& c) {
    return std::string(reinterpret_cast<const char*>(&c), sizeof(Cube));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "tables";
    const auto corners = read_table((std::filesystem::path(dir) / "corners.pdb").string(),
                                    TableKind::Corners, kCornerTableSize);
    const auto edges = read_table((std::filesystem::path(dir) / "edge6.pdb").string(),
                                  TableKind::Edge6, kEdge6TableSize);
    if (!corners || !edges) {
        std::fprintf(stderr, "missing or invalid tables in %s (run ./build_tables)\n", dir.c_str());
        return 1;
    }
    const PatternTables tables{corners->data(), edges->data()};

    // Edge cases.
    {
        const SolveResult r = solve(tables, identity());
        CHECK(r.found && r.moves.empty());
        Cube twisted = identity();
        twisted.co[0] = 1;  // a single twisted corner is unreachable
        CHECK(!is_valid(twisted));
        CHECK(!solve(tables, twisted).found);
    }

    // 1. Optimality against true BFS distances (states at depth 1..5).
    std::unordered_map<std::string, int> true_depth{{key_of(identity()), 0}};
    std::vector<Cube> all_states, layer{identity()};
    std::vector<int> all_depths;
    for (int d = 1; d <= 5; ++d) {
        std::vector<Cube> next;
        for (const Cube& c : layer)
            for (int m = 0; m < kNumMoves; ++m) {
                const Cube child = apply_move(c, m);
                if (true_depth.emplace(key_of(child), d).second) {
                    next.push_back(child);
                    all_states.push_back(child);
                    all_depths.push_back(d);
                }
            }
        layer.swap(next);
    }
    {
        int checked = 0;
        bool ok = true;
        u64 nodes = 0;
        for (size_t i = 0; i < all_states.size(); i += 2999) {
            const SolveResult r = solve(tables, all_states[i]);
            nodes += r.total_nodes();
            if (!r.found || static_cast<int>(r.moves.size()) != all_depths[i] ||
                !equal(apply_moves(all_states[i], r.moves), identity()))
                ok = false;
            ++checked;
        }
        CHECK(ok);
        std::printf("  optimality: %d states with known depth 1..5 solved optimally, %llu nodes\n",
                    checked, static_cast<unsigned long long>(nodes));
    }

    // 2. Random 10-move scrambles.
    {
        u32 seed = 2024;
        bool ok = true;
        u64 nodes = 0;
        const auto start = std::chrono::steady_clock::now();
        constexpr int kScrambles = 10;
        for (int t = 0; t < kScrambles; ++t) {
            std::vector<int> scramble;
            for (int i = 0; i < 10; ++i) scramble.push_back(static_cast<int>(lcg(seed) % kNumMoves));
            const Cube root = apply_moves(identity(), scramble);
            const SolveResult r = solve(tables, root);
            nodes += r.total_nodes();
            const int len = static_cast<int>(r.moves.size());
            if (!r.found || len > 10 || len < static_cast<int>(heuristic(tables, root)) ||
                !equal(apply_moves(root, r.moves), identity()))
                ok = false;
            std::printf("  scramble %2d: solved in %2d moves, %llu nodes\n", t, len,
                        static_cast<unsigned long long>(r.total_nodes()));
        }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        CHECK(ok);
        std::printf("  random scrambles: %d solved, %llu nodes in %.2f s\n", kScrambles,
                    static_cast<unsigned long long>(nodes), seconds);
    }

    return report();
}
