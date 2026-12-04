// test_symmetry.cpp - cube inverse, central-inversion symmetry and generic edge sets (no tables needed).
#include <cstdio>
#include <vector>

#include "check.hpp"
#include "cube/notation.hpp"
#include "cube/symmetry.hpp"
#include "pdb/edge_set.hpp"

using namespace cubegpu;

namespace {
u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

Cube random_cube(u32& seed, int length) {
    Cube c = identity();
    for (int i = 0; i < length; ++i) c = apply_move(c, static_cast<int>(lcg(seed) % kNumMoves));
    return c;
}
}  // namespace

int main() {
    u32 seed = 4242;

    // --- invert ---
    CHECK(equal(invert(identity()), identity()));
    for (int m = 0; m < kNumMoves; ++m) {
        // The inverse of a clockwise quarter turn is the counter-clockwise one, half turns are self-inverse.
        const int face = m / 3, turn = m % 3;
        CHECK(equal(invert(kMoves.m[m]), kMoves.m[face * 3 + (2 - turn)]));
    }
    bool ok = true;
    for (int i = 0; i < 2000; ++i) {
        const Cube c = random_cube(seed, 1 + static_cast<int>(lcg(seed) % 40));
        const Cube inv = invert(c);
        if (!equal(compose(c, inv), identity()) || !equal(compose(inv, c), identity()) ||
            !equal(invert(inv), c) || !is_valid(inv))
            ok = false;
    }
    CHECK(ok);

    // --- central inversion: an automorphism that mirrors the moves ---
    CHECK(equal(mirror_central(identity()), identity()));
    for (int m = 0; m < kNumMoves; ++m)
        CHECK(equal(mirror_central(kMoves.m[m]), kMoves.m[mirror_central_move(m)]));
    ok = true;
    for (int i = 0; i < 2000; ++i) {
        const Cube a = random_cube(seed, 1 + static_cast<int>(lcg(seed) % 40));
        const Cube b = random_cube(seed, 1 + static_cast<int>(lcg(seed) % 40));
        if (!equal(mirror_central(mirror_central(a)), a)) ok = false;                  // involution
        if (!is_valid(mirror_central(a))) ok = false;                                  // stays reachable
        if (!equal(mirror_central(compose(a, b)), compose(mirror_central(a), mirror_central(b)))) ok = false;
        if (!equal(mirror_central(invert(a)), invert(mirror_central(a)))) ok = false;  // commutes with inverse
    }
    CHECK(ok);

    // --- edge sets: index/unrank round trip, S0 equals the existing table layout ---
    const EdgeSet* sets[] = {&kSetS0, &kSetS0c, &kSetS1, &kSetS1c};
    for (const EdgeSet* s : sets) {
        ok = true;
        for (u64 i = 0; i < kEdge6TableSize; i += 4999) {
            const u32 index = static_cast<u32>(i);
            if (edge_set_index(unrank_edge_set(index, *s), *s) != index) ok = false;
        }
        CHECK(ok);
        CHECK(edge_set_index(identity(), *s) == edge_set_index(unrank_edge_set(edge_set_index(identity(), *s), *s), *s));
    }
    ok = true;
    for (int i = 0; i < 2000; ++i) {
        const Cube c = random_cube(seed, 1 + static_cast<int>(lcg(seed) % 40));
        if (edge_set_index(c, kSetS0) != edge6_index(c)) ok = false;
    }
    CHECK(ok);

    // Moves commute with relabelling: indexing after a move equals stepping the unranked projection.
    ok = true;
    for (const EdgeSet* s : sets)
        for (int i = 0; i < 2000; ++i) {
            const Cube c = random_cube(seed, 1 + static_cast<int>(lcg(seed) % 40));
            const int m = static_cast<int>(lcg(seed) % kNumMoves);
            const Cube projected = unrank_edge_set(edge_set_index(c, *s), *s);
            if (edge_set_index(apply_move_edges(projected, m), *s) != edge_set_index(apply_move(c, m), *s)) ok = false;
        }
    CHECK(ok);

    // sigma maps S1 onto its complement S1c (so T_S1 can answer for S1c), but does not do so for S0.
    auto tracked = [](const EdgeSet& s, int piece) { return s.name[piece] < 6; };
    bool s1_ok = true, s0_ok = true;
    for (int p = 0; p < kNumEdges; ++p) {
        if (tracked(kSetS1, p) != tracked(kSetS1c, kOppositeEdge[p])) s1_ok = false;
        if (tracked(kSetS0, p) != tracked(kSetS0c, kOppositeEdge[p])) s0_ok = false;
    }
    CHECK(s1_ok);
    CHECK(!s0_ok);

    return report();
}
