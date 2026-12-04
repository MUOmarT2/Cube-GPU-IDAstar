// test_subtree_cpu.cpp - validates the GPU search logic on the CPU (no GPU needed).
//
//   test_subtree_cpu [TABLES_DIR]      (default ./tables; run build_tables first)
//
// The GPU threads run search_subtree() (src/search/subtree.hpp) on work items produced by
// build_frontier() (src/search/frontier.hpp). Both are __host__ __device__ / host code, so here they
// are run sequentially on the CPU and compared against the recursive reference solve():
//
//   * identical solution and iteration count, and identical per-depth node counts in every iteration
//     except the last (where the frontier version may count extra shallow nodes), for several
//     frontier sizes (1 item = pure iterative DFS, up to millions of items);
//   * single-table heuristics (corners only, edges only) still find the same optimal length.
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

using namespace cubegpu;

namespace {

u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

// The GPU algorithm, run sequentially: frontier on the host, then every item in order.
template <class Policy>
SolveResult solve_via_frontier(const PatternTables& tables, const Cube& root, u64 target_items,
                               u64 max_items = u64{8} << 20) {
    SolveResult result;
    if (!is_valid(root)) return result;
    for (int threshold = Policy::eval(tables, root); threshold <= kMaxSolveDepth; ++threshold) {
        result.iterations.emplace_back();
        IterationStats& stats = result.iterations.back();
        stats.threshold = threshold;

        const Frontier frontier = build_frontier<Policy>(tables, root, threshold, target_items, max_items);
        for (int d = 0; d <= kMaxSolveDepth; ++d) stats.nodes_at_depth[d] = frontier.nodes_at_depth[d];

        SolutionPath path{};
        bool found = frontier.found;
        if (found) path = frontier.solution;

        DepthCounter counter;
        const NeverStop stop;
        for (size_t i = 0; !found && i < frontier.items.size(); ++i)
            found = search_subtree<Policy>(tables, kMoves.m, frontier.items[i], threshold, counter,
                                           stop, path);
        for (int d = 0; d <= kMaxSolveDepth; ++d) stats.nodes_at_depth[d] += counter.per_depth[d];

        if (found) {
            result.found = true;
            result.moves.assign(path.moves, path.moves + path.length);
            return result;
        }
    }
    return result;
}

// Non-final iterations search the whole pruned tree, so their per-depth counts must match exactly.
// The final iteration ends at the first solution. The recursive search then stops mid-tree, while the
// frontier version has already entered every shallow node of its frontier layers, so there the
// per-depth counts can only be >= the reference (and the solution itself must be identical).
bool consistent_iterations(const SolveResult& r, const SolveResult& reference) {
    if (r.iterations.size() != reference.iterations.size()) return false;
    for (size_t i = 0; i < r.iterations.size(); ++i) {
        const bool last = i + 1 == r.iterations.size();
        if (r.iterations[i].threshold != reference.iterations[i].threshold) return false;
        for (int d = 0; d <= kMaxSolveDepth; ++d) {
            const u64 a = r.iterations[i].nodes_at_depth[d];
            const u64 b = reference.iterations[i].nodes_at_depth[d];
            if (last ? a < b : a != b) return false;
        }
    }
    return true;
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

    // Scrambles: the fixed 12-move one from the README plus random 6..11-move ones.
    std::vector<std::vector<int>> scrambles;
    scrambles.push_back(*parse_moves("R U2 F' D L B R2 U' F2 L' D2 B"));
    scrambles.push_back({});  // already solved
    u32 seed = 99;
    for (int len = 6; len <= 11; ++len) {
        std::vector<int> s;
        for (int i = 0; i < len; ++i) s.push_back(static_cast<int>(lcg(seed) % kNumMoves));
        scrambles.push_back(s);
    }

    // 1. Frontier + iterative subtree search == recursive reference, for several frontier sizes.
    const u64 targets[] = {1, 40, 3000, 200000, 5000000};
    for (const auto& scramble : scrambles) {
        const Cube root = apply_moves(identity(), scramble);
        const SolveResult reference = solve(tables, root);
        CHECK(reference.found);
        CHECK(reference.found && equal(apply_moves(root, reference.moves), identity()));
        // Each target is run with the default cap and with tiny caps (500 and 5000 items), which force
        // layer expansions to be aborted and undone.
        for (const u64 target : targets)
         for (const u64 cap : {u64{8} << 20, u64{5000}, u64{500}}) {
            const SolveResult r = solve_via_frontier<HeuristicBoth>(tables, root, target, cap);
            const bool ok = r.found == reference.found && r.moves == reference.moves &&
                            consistent_iterations(r, reference);
            CHECK(ok);
            if (!ok)
                std::printf("  MISMATCH: scramble '%s', frontier target %llu, cap %llu\n",
                            moves_to_string(scramble).c_str(), static_cast<unsigned long long>(target),
                            static_cast<unsigned long long>(cap));
        }
        std::printf("  scramble of %2zu moves: optimal %2zu moves, %llu nodes (reference)\n",
                    scramble.size(), reference.moves.size(),
                    static_cast<unsigned long long>(reference.total_nodes()));
    }

    // 2. Single-table heuristics find the same optimal length (shorter scrambles: weaker pruning).
    for (const auto& scramble : scrambles) {
        if (scramble.size() > 10) continue;
        const Cube root = apply_moves(identity(), scramble);
        const SolveResult both = solve(tables, root);
        const SolveResult c = solve_via_frontier<HeuristicCornersOnly>(tables, root, 3000);
        const SolveResult e = solve_via_frontier<HeuristicEdgesOnly>(tables, root, 3000);
        CHECK(c.found && c.moves.size() == both.moves.size());
        CHECK(e.found && e.moves.size() == both.moves.size());
        CHECK(c.found && equal(apply_moves(root, c.moves), identity()));
        CHECK(e.found && equal(apply_moves(root, e.moves), identity()));
        std::printf("  %2zu-move scramble: nodes both %llu | corners only %llu | edges only %llu\n",
                    scramble.size(), static_cast<unsigned long long>(both.total_nodes()),
                    static_cast<unsigned long long>(c.total_nodes()),
                    static_cast<unsigned long long>(e.total_nodes()));
    }

    // 3. Multi-core frontier: same items in the same order and same counts for any thread count,
    //    also when the cap aborts an expansion.
    {
        const Cube root = apply_moves(identity(), *parse_moves("R U2 F' D L B R2 U' F2 L' D2 B"));
        const int threshold = 12;
        for (const u64 cap : {u64{8} << 20, u64{20000}}) {
            const Frontier one = build_frontier<HeuristicBoth>(tables, root, threshold, 300000, cap, 1);
            for (const int threads : {2, 3, 8, 0}) {
                const Frontier many = build_frontier<HeuristicBoth>(tables, root, threshold, 300000, cap, threads);
                bool same = one.depth == many.depth && one.items.size() == many.items.size() &&
                            one.found == many.found;
                for (int d = 0; d <= kMaxSolveDepth; ++d)
                    same = same && one.nodes_at_depth[d] == many.nodes_at_depth[d];
                for (size_t i = 0; same && i < one.items.size(); ++i)
                    same = equal(one.items[i].state, many.items[i].state) &&
                           one.items[i].prefix == many.items[i].prefix;
                CHECK(same);
            }
            std::printf("  frontier (cap %llu): depth %d, %zu items identical for 1/2/3/8/auto threads\n",
                        static_cast<unsigned long long>(cap), one.depth, one.items.size());
        }
    }

    // 4. The GPU expansion step (expand_node, applied layer by layer) continues a small frontier
    //    into exactly the frontier the CPU builds directly (host emulation of expand_kernel).
    {
        const Cube root = apply_moves(identity(), *parse_moves("R U2 F' D L B R2 U' F2 L' D2 B"));
        const int threshold = 12;
        const Frontier direct = build_frontier<HeuristicBoth>(tables, root, threshold, 300000, u64{8} << 20, 1);
        const Frontier small = build_frontier<HeuristicBoth>(tables, root, threshold, 1000, u64{8} << 20, 1);
        std::vector<WorkItem> layer = small.items;
        int g = small.depth;
        while (layer.size() < 300000 && g < threshold && g < kMaxSplitDepth) {
            std::vector<WorkItem> next;
            for (const WorkItem& item : layer) {
                WorkItem kids[kNumMoves];
                int n = 0;
                if (expand_node<HeuristicBoth>(tables, kMoves.m, item, threshold, kids, n) == Expansion::Solved) break;
                next.insert(next.end(), kids, kids + n);
            }
            layer = std::move(next);
            ++g;
        }
        bool same = g == direct.depth && layer.size() == direct.items.size();
        for (size_t i = 0; same && i < layer.size(); ++i)
            same = equal(layer[i].state, direct.items[i].state) && layer[i].prefix == direct.items[i].prefix &&
                   layer[i].g == direct.items[i].g && layer[i].last_face == direct.items[i].last_face;
        CHECK(same);
        std::printf("  GPU-style expansion: %zu items at depth %d, identical to the direct CPU frontier\n", layer.size(), g);
    }

    // 5. The S1 heuristics (early-exit exceeds()) also reproduce the reference search exactly.
    if (const auto s1t = read_table((std::filesystem::path(dir) / "edge6_s1.pdb").string(), TableKind::Edge6S1, kEdge6TableSize)) {
        const PatternTables t1{corners->data(), s1t->data()};
        for (const auto& scramble : scrambles) {
            if (scramble.size() > 10) continue;
            const Cube root = apply_moves(identity(), scramble);
            const SolveResult ref_sym = solve<HeuristicS1Sym>(t1, root);
            const SolveResult ref_inv = solve<HeuristicS1Inverse>(t1, root);
            const SolveResult got_sym = solve_via_frontier<HeuristicS1Sym>(t1, root, 3000);
            const SolveResult got_inv = solve_via_frontier<HeuristicS1Inverse>(t1, root, 3000);
            CHECK(ref_sym.found && ref_inv.found && ref_sym.moves.size() == ref_inv.moves.size());
            CHECK(got_sym.found && got_sym.moves == ref_sym.moves && consistent_iterations(got_sym, ref_sym));
            CHECK(got_inv.found && got_inv.moves == ref_inv.moves && consistent_iterations(got_inv, ref_inv));
        }
        std::printf("  S1 heuristics: frontier + subtree search matches the reference\n");
    } else {
        std::printf("  (tables/edge6_s1.pdb missing: S1 search checks skipped)\n");
    }

    return report();
}
