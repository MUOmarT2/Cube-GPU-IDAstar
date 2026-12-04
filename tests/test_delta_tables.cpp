// test_delta_tables.cpp - the child-delta tables (src/search/delta_tables.hpp) on the CPU.
//
// The full tables (about 1 GB) are built on the GPU in production. Here they are allocated zeroed
// (the OS maps pages lazily) and only the entries the test needs are filled, with the SAME builder
// functions the GPU kernel calls. Checks:
//   1. unrank_s1 / unrank_corners invert the index functions;
//   2. every entry's steps reproduce the byte table's value for each of the 18 children, and the
//      mirrored lookup (move mirror_central_move(m) on the mirrored parent) is right;
//   3. child_exceeds(entries, m, b) == HeuristicS1Sym::exceeds(parent * m, b) for all b;
//   4. the group search with delta tables enters exactly the reference's nodes (complete iterations),
//      finds an optimal valid solution.
// Needs tables/corners.pdb and tables/edge6_s1.pdb.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "check.hpp"
#include "cube/notation.hpp"
#include "pdb/table_io.hpp"
#include "search/delta_tables.hpp"
#include "search/frontier.hpp"
#include "search/heuristic_s1.hpp"
#include "search/ida_cpu.hpp"
#include "search/packed_cube.hpp"
#include "search/warp_search.hpp"

using namespace cubegpu;

namespace {

u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

struct SparseDeltas {
    u64* corners = static_cast<u64*>(std::calloc(kCornerTableSize, sizeof(u64)));
    u64* s1 = static_cast<u64*>(std::calloc(kEdge6TableSize, sizeof(u64)));
    ~SparseDeltas() { std::free(corners); std::free(s1); }
    // An entry is never 0 (h = 0 is only the solved state, whose steps are all +1).
    void ensure(const PatternTables& t, const Cube& c) {
        const u32 ci = corner_index(c);
        if (corners[ci] == 0) corners[ci] = corner_delta_entry(t.corners, kMoves.m, ci);
        const s1::EdgeIndices e = s1::edge_indices(c);
        if (s1[e.direct] == 0) s1[e.direct] = s1_delta_entry(t.edge6, kMoves.m, e.direct);
        if (s1[e.mirrored] == 0) s1[e.mirrored] = s1_delta_entry(t.edge6, kMoves.m, e.mirrored);
    }
};

// Fills the entries of every node the search expands at this threshold.
void fill(SparseDeltas& d, const PatternTables& t, const Cube& c, int g, int last, int threshold) {
    const int budget = threshold - g;
    if (HeuristicS1Sym::exceeds(t, c, budget) || equal(c, identity()) || budget < 1) return;
    d.ensure(t, c);
    const u32 mask = allowed_moves(last);
    for (int m = 0; m < kNumMoves; ++m)
        if (mask & (1u << m)) fill(d, t, apply_move(c, kMoves.m[m]), g + 1, next_face(m), threshold);
}

SolveResult solve_via_groups_delta(SparseDeltas& d, PatternTables tables, const Cube& root, u64 target_items) {
    SolveResult result;
    const PackedMoveTable packed_moves = build_packed_moves(kMoves.m);
    const int start = HeuristicS1Sym::eval(tables, root);
    for (int threshold = start; threshold <= kMaxSolveDepth; ++threshold) {
        fill(d, tables, root, 0, kNoFace, threshold);
        PatternTables with = tables;
        with.delta_corners = d.corners;
        with.delta_s1 = d.s1;
        result.iterations.emplace_back();
        IterationStats& stats = result.iterations.back();
        stats.threshold = threshold;
        const Frontier frontier = build_frontier<HeuristicS1Sym>(tables, root, threshold, target_items);
        for (int i = 0; i <= kMaxSolveDepth; ++i) stats.nodes_at_depth[i] = frontier.nodes_at_depth[i];
        SolutionPath path{};
        bool found = frontier.found;
        if (found) path = frontier.solution;
        DepthCounter counter;
        for (size_t i = 0; !found && i < frontier.items.size(); ++i) {
            if (frontier.items[i].last_face == kNoFace) continue;
            found = emulate_group_search_delta<HeuristicS1Sym>(with, packed_moves.m, frontier.items[i], threshold, counter, path);
        }
        for (int i = 0; i <= kMaxSolveDepth; ++i) stats.nodes_at_depth[i] += counter.per_depth[i];
        if (found) {
            result.found = true;
            result.moves.assign(path.moves, path.moves + path.length);
            return result;
        }
    }
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "tables";
    const auto corners = read_table((std::filesystem::path(dir) / "corners.pdb").string(), TableKind::Corners, kCornerTableSize);
    const auto s1t = read_table((std::filesystem::path(dir) / "edge6_s1.pdb").string(), TableKind::Edge6S1, kEdge6TableSize);
    if (!corners || !s1t) {
        std::fprintf(stderr, "missing or invalid tables in %s (corners.pdb, edge6_s1.pdb)\n", dir.c_str());
        return 1;
    }
    const PatternTables tables{corners->data(), s1t->data()};
    SparseDeltas deltas;

    // 1. unrank round trips.
    u32 seed = 11;
    for (int i = 0; i < 20000; ++i) {
        const u32 ci = (lcg(seed) * 7919u + lcg(seed)) % kCornerTableSize;
        const u32 si = (lcg(seed) * 7919u + lcg(seed)) % kEdge6TableSize;
        CHECK(corner_index(unrank_corners(ci)) == ci);
        CHECK(s1::edge_indices(unrank_s1(si)).direct == si);
    }
    std::printf("  unrank_corners / unrank_s1 invert the index functions (20000 random indices each)\n");

    // 2 + 3. Entries and child_exceeds on random cubes (random walks of 0..24 moves).
    int cubes = 0;
    for (int trial = 0; trial < 1500; ++trial) {
        Cube c = identity();
        const int len = static_cast<int>(lcg(seed) % 25);
        for (int i = 0; i < len; ++i) c = apply_move(c, kMoves.m[lcg(seed) % kNumMoves]);
        deltas.ensure(tables, c);
        const ParentEntries pe = parent_entries(PatternTables{tables.corners, tables.edge6, nullptr, 0, 0, deltas.corners, deltas.s1}, c);
        const s1::EdgeIndices e = s1::edge_indices(c);
        CHECK(delta_value(pe.corners) == tables.corners[corner_index(c)]);
        CHECK(delta_value(pe.s1) == tables.edge6[e.direct]);
        CHECK(delta_value(pe.s1_mirrored) == tables.edge6[e.mirrored]);
        {   // the same entries through the packed state
            const PatternTables with{tables.corners, tables.edge6, nullptr, 0, 0, deltas.corners, deltas.s1};
            const ParentEntries pp = parent_entries(with, pack(c));
            CHECK(pp.corners == pe.corners && pp.s1 == pe.s1 && pp.s1_mirrored == pe.s1_mirrored);
        }
        for (int m = 0; m < kNumMoves; ++m) {
            const Cube child = apply_move(c, kMoves.m[m]);
            const s1::EdgeIndices ce = s1::edge_indices(child);
            CHECK(delta_value(pe.corners) + delta_step(pe.corners, m) == tables.corners[corner_index(child)]);
            CHECK(delta_value(pe.s1) + delta_step(pe.s1, m) == tables.edge6[ce.direct]);
            CHECK(delta_value(pe.s1_mirrored) + delta_step(pe.s1_mirrored, mirror_central_move(m)) == tables.edge6[ce.mirrored]);
            for (int b = 0; b <= 13; ++b)
                CHECK(child_exceeds(pe, m, b) == HeuristicS1Sym::exceeds(tables, child, b));
        }
        ++cubes;
    }
    std::printf("  %d random cubes: entries reproduce all 18 children (corners, S1, mirrored S1), child_exceeds == S1Sym::exceeds for budgets 0..13\n", cubes);

    // 4. Search.
    std::vector<std::vector<int>> scrambles;
    scrambles.push_back(*parse_moves("R U2 F' D L B R2"));
    scrambles.push_back(*parse_moves("U R F D L B U' R'"));
    for (int len = 3; len <= 9; ++len) {
        std::vector<int> s;
        for (int i = 0; i < len; ++i) s.push_back(static_cast<int>(lcg(seed) % kNumMoves));
        scrambles.push_back(s);
    }
    for (const auto& scramble : scrambles) {
        const Cube root = apply_moves(identity(), scramble);
        const SolveResult reference = solve<HeuristicS1Sym>(tables, root);
        for (const u64 target : {u64{20}, u64{3000}}) {
            const SolveResult got = solve_via_groups_delta(deltas, tables, root, target);
            bool ok = reference.found && got.found && got.moves.size() == reference.moves.size() &&
                      equal(apply_moves(root, got.moves), identity()) &&
                      got.iterations.size() == reference.iterations.size();
            for (size_t i = 0; ok && i + 1 < got.iterations.size(); ++i)
                for (int d = 0; d <= kMaxSolveDepth; ++d)
                    if (got.iterations[i].nodes_at_depth[d] != reference.iterations[i].nodes_at_depth[d]) ok = false;
            CHECK(ok);
            if (!ok) std::printf("  MISMATCH: scramble '%s', target %llu\n", moves_to_string(scramble).c_str(),
                                 static_cast<unsigned long long>(target));
        }
    }
    std::printf("  group search with delta tables == reference on %zu scrambles (counts of complete iterations, length, validity)\n", scrambles.size());
    return report();
}
