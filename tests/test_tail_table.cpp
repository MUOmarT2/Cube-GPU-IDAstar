// test_tail_table.cpp - the tail table (src/search/tail_table.hpp) and the searches that use it.
//
//   1. table sizes: 1, 19, 262, 3502, 46741, 621649 states for depth 0..5;
//   2. every cube reached by a walk of n <= k moves is found, with a distance <= n, and the stored
//      moves really solve it; a cube far from solved is not found;
//   3. with the table on (k = 1..5) the per-thread search (search_subtree) and the group search
//      (emulate_group_search) find a solution of the reference's optimal length that solves the cube;
//      in every complete iteration the node counts equal the reference's down to depth T - k, and
//      never exceed it below.
// Needs tables/corners.pdb and tables/edge6.pdb (and edge6_s1.pdb for the S1 policy; skipped if missing).
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "check.hpp"
#include "cube/notation.hpp"
#include "pdb/table_io.hpp"
#include "search/frontier.hpp"
#include "search/heuristic_s1.hpp"
#include "search/ida_cpu.hpp"
#include "search/subtree.hpp"
#include "search/tail_table.hpp"
#include "search/warp_search.hpp"

using namespace cubegpu;

namespace {

u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

enum class Kernel { Thread, Group };

template <class Policy>
SolveResult solve_via(Kernel kernel, const PatternTables& tables, const Cube& root, u64 target_items) {
    SolveResult result;
    for (int threshold = Policy::eval(tables, root); threshold <= kMaxSolveDepth; ++threshold) {
        result.iterations.emplace_back();
        IterationStats& stats = result.iterations.back();
        stats.threshold = threshold;
        const Frontier frontier = build_frontier<Policy>(tables, root, threshold, target_items);
        for (int d = 0; d <= kMaxSolveDepth; ++d) stats.nodes_at_depth[d] = frontier.nodes_at_depth[d];
        SolutionPath path{};
        bool found = frontier.found;
        if (found) path = frontier.solution;
        DepthCounter counter;
        const NeverStop stop;
        for (size_t i = 0; !found && i < frontier.items.size(); ++i) {
            if (kernel == Kernel::Thread)
                found = search_subtree<Policy>(tables, kMoves.m, frontier.items[i], threshold, counter, stop, path);
            else if (frontier.items[i].last_face != kNoFace)
                found = emulate_group_search<Policy>(tables, kMoves.m, frontier.items[i], threshold, counter, path);
        }
        for (int d = 0; d <= kMaxSolveDepth; ++d) stats.nodes_at_depth[d] += counter.per_depth[d];
        if (found) {
            result.found = true;
            result.moves.assign(path.moves, path.moves + path.length);
            return result;
        }
    }
    return result;
}

template <class Policy>
void check_policy(const char* name, const PatternTables& base, const std::vector<std::vector<int>>& scrambles) {
    for (int k = 1; k <= 5; ++k) {
        const TailTable tail = build_tail_table(k);
        PatternTables tables = base;
        tables.tail = tail.slots.data();
        tables.tail_mask = tail.mask;
        tables.tail_depth = k;
        for (const auto& scramble : scrambles) {
            const Cube root = apply_moves(identity(), scramble);
            const SolveResult reference = solve<Policy>(base, root);
            for (const Kernel kernel : {Kernel::Thread, Kernel::Group}) {
                for (const u64 target : {u64{20}, u64{3000}}) {
                    const SolveResult got = solve_via<Policy>(kernel, tables, root, target);
                    bool ok = reference.found && got.found && got.moves.size() == reference.moves.size() &&
                              equal(apply_moves(root, got.moves), identity()) &&
                              got.iterations.size() == reference.iterations.size();
                    for (size_t i = 0; ok && i + 1 < got.iterations.size(); ++i) {
                        const int T = got.iterations[i].threshold;
                        for (int d = 0; d <= kMaxSolveDepth; ++d) {
                            const u64 a = got.iterations[i].nodes_at_depth[d];
                            const u64 b = reference.iterations[i].nodes_at_depth[d];
                            if (d <= T - k ? a != b : a > b) ok = false;
                        }
                    }
                    CHECK(ok);
                    if (!ok)
                        std::printf("  MISMATCH (%s, k=%d, %s): scramble '%s', frontier target %llu\n", name, k,
                                    kernel == Kernel::Thread ? "thread" : "group", moves_to_string(scramble).c_str(),
                                    static_cast<unsigned long long>(target));
                }
            }
        }
    }
    std::printf("  %-8s: k = 1..5, %zu scrambles, thread + group search == reference (length, validity, counts to depth T-k)\n",
                name, scrambles.size());
}

}  // namespace

int main(int argc, char** argv) {
    // 1. Sizes.
    {
        const size_t expected[] = {1, 19, 262, 3502, 46741, 621649};
        for (int k = 0; k <= kMaxTailDepth; ++k) {
            const TailTable t = build_tail_table(k);
            CHECK(t.states == expected[k]);
            CHECK(t.slots.size() >= 2 * t.states);
        }
        std::printf("  table sizes 1, 19, 262, 3502, 46741, 621649 for depth 0..5\n");
    }
    // 2. Lookups.
    {
        const TailTable t = build_tail_table(4);
        u32 seed = 5;
        int hits = 0;
        for (int trial = 0; trial < 3000; ++trial) {
            const int n = 1 + static_cast<int>(lcg(seed) % 4);
            Cube c = identity();
            for (int i = 0; i < n; ++i) c = apply_move(c, kMoves.m[lcg(seed) % kNumMoves]);
            u32 info = 0;
            const bool found = tail_find(t.slots.data(), t.mask, c, info);
            CHECK(found);
            if (!found) continue;
            ++hits;
            CHECK(tail_length(info) <= n);
            Cube s = c;
            for (int i = 0; i < tail_length(info); ++i) s = apply_move(s, kMoves.m[tail_move(info, i)]);
            CHECK(equal(s, identity()));
        }
        int far_hits = 0;
        for (int trial = 0; trial < 3000; ++trial) {
            Cube c = identity();
            for (int i = 0; i < 25; ++i) c = apply_move(c, kMoves.m[lcg(seed) % kNumMoves]);
            u32 info = 0;
            if (tail_find(t.slots.data(), t.mask, c, info)) ++far_hits;
        }
        CHECK(far_hits == 0);
        std::printf("  lookups: %d near cubes found and solved by the stored moves, %d of 3000 far cubes found\n", hits, far_hits);
    }

    const std::string dir = argc > 1 ? argv[1] : "tables";
    const auto corners = read_table((std::filesystem::path(dir) / "corners.pdb").string(), TableKind::Corners, kCornerTableSize);
    const auto edges = read_table((std::filesystem::path(dir) / "edge6.pdb").string(), TableKind::Edge6, kEdge6TableSize);
    if (!corners || !edges) {
        std::fprintf(stderr, "missing or invalid tables in %s (run ./build_tables)\n", dir.c_str());
        return 1;
    }
    const PatternTables tables{corners->data(), edges->data()};

    std::vector<std::vector<int>> scrambles;
    scrambles.push_back(*parse_moves("R U2 F' D L B R2 U' F2 L' D2 B"));
    u32 seed = 99;
    for (int len = 2; len <= 10; ++len) {
        std::vector<int> s;
        for (int i = 0; i < len; ++i) s.push_back(static_cast<int>(lcg(seed) % kNumMoves));
        scrambles.push_back(s);
    }
    check_policy<HeuristicBoth>("both", tables, scrambles);
    if (const auto s1t = read_table((std::filesystem::path(dir) / "edge6_s1.pdb").string(), TableKind::Edge6S1, kEdge6TableSize)) {
        const PatternTables t1{corners->data(), s1t->data()};
        check_policy<HeuristicS1Sym>("s1sym", t1, {scrambles[0], scrambles[4], scrambles[6], scrambles[8]});
    } else {
        std::printf("  (tables/edge6_s1.pdb missing: S1 checks skipped)\n");
    }
    return report();
}
