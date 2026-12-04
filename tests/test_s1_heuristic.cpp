// test_s1_heuristic.cpp - the single-pass S1 indices equal the reference (relabel + mirror_central),
// and HeuristicS1Sym equals the lab's LabS1Sym on real tables.
#include <cstdio>
#include <filesystem>

#include "check.hpp"
#include "pdb/table_io.hpp"
#include "search/heuristic_s1.hpp"
#include "search/lab_heuristics.hpp"

using namespace cubegpu;

namespace {
u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }
Cube random_cube(u32& seed) {
    Cube c = identity();
    const int len = 1 + static_cast<int>(lcg(seed) % 60);
    for (int k = 0; k < len; ++k) c = apply_move(c, static_cast<int>(lcg(seed) % kNumMoves));
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "tables";
    u32 seed = 4242;
    for (int i = 0; i < 100000; ++i) {
        const Cube c = random_cube(seed);
        const s1::EdgeIndices e = s1::edge_indices(c);
        CHECK(e.direct == edge_set_index(c, kSetS1));
        CHECK(e.mirrored == edge_set_index(mirror_central(c), kSetS1));
    }
    CHECK(s1::edge_indices(identity()).direct == edge_set_index(identity(), kSetS1));

    const auto corners = read_table((std::filesystem::path(dir) / "corners.pdb").string(), TableKind::Corners, kCornerTableSize);
    const auto s1t = read_table((std::filesystem::path(dir) / "edge6_s1.pdb").string(), TableKind::Edge6S1, kEdge6TableSize);
    if (corners && s1t) {
        const PatternTables t{corners->data(), s1t->data()};
        const LabTables lt{corners->data(), nullptr, nullptr, s1t->data(), nullptr};
        for (int i = 0; i < 20000; ++i) {
            const Cube c = random_cube(seed);
            CHECK(HeuristicS1Sym::eval(t, c) == LabS1Sym::eval(lt, c));
            // the lab's 6-lookup variant also looks up the corner table on the inverse: same value
            CHECK(HeuristicS1Inverse::eval(t, c) == LabS1SymInverse::eval(lt, c));
            // exceeds() is exactly (eval > budget), for every budget
            for (int budget = 0; budget <= 14; ++budget) {
                CHECK(HeuristicS1Sym::exceeds(t, c, budget) == (HeuristicS1Sym::eval(t, c) > budget));
                CHECK(HeuristicS1Inverse::exceeds(t, c, budget) == (HeuristicS1Inverse::eval(t, c) > budget));
                CHECK(HeuristicBoth::exceeds(t, c, budget) == (HeuristicBoth::eval(t, c) > budget));
                CHECK(HeuristicCornersOnly::exceeds(t, c, budget) == (HeuristicCornersOnly::eval(t, c) > budget));
                CHECK(HeuristicEdgesOnly::exceeds(t, c, budget) == (HeuristicEdgesOnly::eval(t, c) > budget));
            }
        }
    } else {
        std::printf("  (tables/edge6_s1.pdb missing: table comparison skipped)\n");
    }
    return report();
}
