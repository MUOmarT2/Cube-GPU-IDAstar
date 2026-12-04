// test_warp_search_cpu.cpp - the group-cooperative search (src/search/warp_search.hpp), run on the CPU
// with the lanes emulated one after another, against the recursive reference solver.
//
//   * every complete (non-final) IDA* iteration enters exactly the same nodes (per-depth counts equal);
//   * the final iteration finds a solution of the same, optimal length that really solves the cube
//     (it may be a different solution: a solved child is noticed when its parent is expanded);
//   * the lane/move table matches the canonical move rules and every node fits in the group.
// Needs tables/corners.pdb and tables/edge6.pdb (and edge6_s1.pdb for the S1 policies; skipped if missing).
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
#include "search/warp_search.hpp"

using namespace cubegpu;

namespace {

u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

// IDA* with the CPU frontier (depth >= 1) and the group search on every item, in order.
template <class Policy>
SolveResult solve_via_groups(const PatternTables& tables, const Cube& root, u64 target_items) {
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
        for (size_t i = 0; !found && i < frontier.items.size(); ++i) {
            if (frontier.items[i].last_face == kNoFace) { std::printf("  root item in frontier\n"); return result; }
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
void check_policy(const char* name, const PatternTables& tables, const std::vector<std::vector<int>>& scrambles) {
    for (const auto& scramble : scrambles) {
        const Cube root = apply_moves(identity(), scramble);
        const SolveResult reference = solve<Policy>(tables, root);
                for (const u64 target : {u64{20}, u64{3000}}) {  // small frontier = deep group searches
        const SolveResult got = solve_via_groups<Policy>(tables, root, target);
        bool ok = reference.found && got.found && got.moves.size() == reference.moves.size() &&
                  equal(apply_moves(root, got.moves), identity()) &&
                  got.iterations.size() == reference.iterations.size();
        for (size_t i = 0; ok && i + 1 < got.iterations.size(); ++i)
            for (int d = 0; d <= kMaxSolveDepth; ++d)
                if (got.iterations[i].nodes_at_depth[d] != reference.iterations[i].nodes_at_depth[d]) ok = false;
        CHECK(ok);
        if (!ok) std::printf("  MISMATCH (%s): scramble '%s', frontier target %llu\n", name,
                             moves_to_string(scramble).c_str(), static_cast<unsigned long long>(target));
        }
    }
    std::printf("  %-8s: %zu scrambles, group search == reference (counts of complete iterations, length, validity)\n",
                name, scrambles.size());
}

}  // namespace

int main(int argc, char** argv) {
    // 1. Lane/move table.
    {
        u8 table[kLaneFaces * kGroupLanes];
        fill_lane_moves(table);
        for (int face = 0; face < kLaneFaces; ++face) {
            const u32 mask = allowed_moves(face);
            std::vector<int> moves;
            for (int move = 0; move < kNumMoves; ++move)
                if (mask & (1u << move)) moves.push_back(move);
            if (face != kNoFace) CHECK(static_cast<int>(moves.size()) <= kGroupLanes);  // every node but the root fits
            bool ok = true;
            for (int lane = 0; lane < kGroupLanes; ++lane) {
                const u8 expected = lane < static_cast<int>(moves.size()) ? static_cast<u8>(moves[lane]) : kNoLaneMove;
                if (table[face * kGroupLanes + lane] != expected) ok = false;
            }
            if (face != kNoFace) CHECK(ok);  // (the root has 18 moves: only its first 16 lanes would be filled)
        }
        std::printf("  lane/move table checked for all %d last-face states\n", kLaneFaces);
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
    u32 seed = 77;
    for (int len = 5; len <= 11; ++len) {
        std::vector<int> s;
        for (int i = 0; i < len; ++i) s.push_back(static_cast<int>(lcg(seed) % kNumMoves));
        scrambles.push_back(s);
    }

    // 2. Group search vs reference, for the basic policies...
    check_policy<HeuristicBoth>("both", tables, scrambles);
    check_policy<HeuristicCornersOnly>("corners", tables, {scrambles[0], scrambles[1], scrambles[2], scrambles[3]});

    // 3. ...and the S1 policies.
    if (const auto s1t = read_table((std::filesystem::path(dir) / "edge6_s1.pdb").string(), TableKind::Edge6S1, kEdge6TableSize)) {
        const PatternTables t1{corners->data(), s1t->data()};
        check_policy<HeuristicS1Sym>("s1sym", t1, scrambles);
        check_policy<HeuristicS1Inverse>("s1inv", t1, scrambles);
    } else {
        std::printf("  (tables/edge6_s1.pdb missing: S1 checks skipped)\n");
    }
    return report();
}
