// test_cube.cpp - host-only tests for the cube model, moves and ranking.
// Plain C++17, no framework: each CHECK records a failure, main returns non-zero if any failed.
#include <cstdio>
#include <vector>

#include "check.hpp"
#include "cube/ranking.hpp"

using namespace cubegpu;

// Deterministic generator so failures are reproducible.
static u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

static Cube apply_sequence(Cube c, const std::vector<int>& seq) {
    for (int m : seq) c = apply_move(c, m);
    return c;
}

// Smallest k >= 1 such that repeating `seq` k times returns to the identity.
static int order_of(const std::vector<int>& seq) {
    Cube c = identity();
    for (int k = 1; k <= 1000; ++k) {
        c = apply_sequence(c, seq);
        if (equal(c, identity())) return k;
    }
    return -1;
}

// Move ids: face*3 + {0: cw, 1: half, 2: ccw}; faces U=0 R=1 F=2 D=3 L=4 B=5.
constexpr int U = 0, U2 = 1, Up = 2, R = 3, R2 = 4, Rp = 5, F = 6, Fp = 8, B = 15;

static void test_moves() {
    // Every quarter turn has order 4, every half turn order 2, and ccw undoes cw.
    for (int f = 0; f < kNumFaces; ++f) {
        CHECK(order_of({f * 3}) == 4);
        CHECK(order_of({f * 3 + 1}) == 2);
        CHECK(order_of({f * 3 + 2}) == 4);
        CHECK(equal(apply_sequence(identity(), {f * 3, f * 3 + 2}), identity()));
        CHECK(equal(apply_sequence(identity(), {f * 3, f * 3}), kMoves.m[f * 3 + 1]));
    }
    // Classic group-theory sanity values.
    CHECK(order_of({R, U, Rp, Up}) == 6);   // "sexy move"
    CHECK(order_of({R, U}) == 105);
    CHECK(order_of({F, B}) == 4);

    // F and B flip four edges and twist corners; U, D, R, L flip nothing (this convention).
    for (int f = 0; f < kNumFaces; ++f) {
        const Cube& c = kMoves.m[f * 3];
        int flips = 0, twists = 0;
        for (int i = 0; i < kNumEdges; ++i) flips += c.eo[i];
        for (int i = 0; i < kNumCorners; ++i) twists += c.co[i] ? 1 : 0;
        const bool fb = (f == 2 || f == 5);
        CHECK(flips == (fb ? 4 : 0));
        const bool rlfb = (f == 1 || f == 2 || f == 4 || f == 5);
        CHECK(twists == (rlfb ? 4 : 0));
    }
    // Moves preserve reachability invariants along a random walk.
    u32 s = 12345;
    Cube c = identity();
    for (int i = 0; i < 20000; ++i) {
        c = apply_move(c, static_cast<int>(lcg(s) % kNumMoves));
        CHECK(is_valid(c));
    }
    // A move on U/D never touches corner twist; all-moves group closure sanity: U2 == U*U.
    CHECK(equal(kMoves.m[U2], compose(kMoves.m[U], kMoves.m[U])));
    CHECK(equal(kMoves.m[Up], compose(kMoves.m[U2], kMoves.m[U])));
    CHECK(equal(kMoves.m[R2], compose(kMoves.m[R], kMoves.m[R])));
}

static void test_rank_arrangement() {
    // Identity -> 0, reversed -> n! - 1.
    u8 id8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    u8 rev8[8] = {7, 6, 5, 4, 3, 2, 1, 0};
    CHECK(rank_arrangement(id8, 8, 8) == 0);
    CHECK(rank_arrangement(rev8, 8, 8) == kCornerPermCount - 1);

    // Worked example from the README: [2,0,3,1] has rank 13 (n = 4).
    u8 ex[4] = {2, 0, 3, 1};
    CHECK(rank_arrangement(ex, 4, 4) == 13);

    // Exhaustive bijection for full permutations of 8.
    {
        u8 out[8];
        bool ok = true;
        for (u32 r = 0; r < kCornerPermCount; ++r) {
            unrank_arrangement(r, 8, 8, out);
            if (rank_arrangement(out, 8, 8) != r) ok = false;
        }
        CHECK(ok);
    }
    // Exhaustive bijection for 6-of-12 placements, plus extremes.
    {
        u8 out[6];
        bool ok = true;
        for (u32 r = 0; r < kEdge6PlacementCount; ++r) {
            unrank_arrangement(r, 6, 12, out);
            // distinct and in range
            u32 mask = 0;
            for (int i = 0; i < 6; ++i) {
                if (out[i] >= 12 || (mask & (1u << out[i]))) ok = false;
                mask |= 1u << out[i];
            }
            if (rank_arrangement(out, 6, 12) != r) ok = false;
        }
        CHECK(ok);
        u8 first[6] = {0, 1, 2, 3, 4, 5};
        u8 last[6] = {11, 10, 9, 8, 7, 6};
        CHECK(rank_arrangement(first, 6, 12) == 0);
        CHECK(rank_arrangement(last, 6, 12) == kEdge6PlacementCount - 1);
    }
}

static void test_twist_and_flip() {
    // Corner twist: every value 0..2186 round-trips, and the implied 8th twist keeps sum % 3 == 0.
    bool ok = true;
    for (u32 t = 0; t < kCornerTwistCount; ++t) {
        Cube c = unrank_corners(t);  // perm rank 0, twist t
        if (corner_twist(c) != t) ok = false;
        int sum = 0;
        for (int i = 0; i < 8; ++i) sum += c.co[i];
        if (sum % 3 != 0) ok = false;
    }
    CHECK(ok);
    // Edge flips: all 64 patterns round-trip.
    ok = true;
    for (u32 f = 0; f < kEdge6FlipCount; ++f) {
        if (edge6_index(unrank_edges6(f)) != f) ok = false;  // placement rank 0 -> index == flips
    }
    CHECK(ok);
}

static void test_indices() {
    CHECK(corner_index(identity()) == 0);
    CHECK(edge6_index(identity()) == 0);

    // Sampled round trips over the whole index space (prime stride covers all residues).
    {
        bool ok = true;
        for (u64 i = 0; i < kCornerTableSize; i += 9973)
            if (corner_index(unrank_corners(static_cast<u32>(i))) != i) ok = false;
        const u32 last = kCornerTableSize - 1;
        if (corner_index(unrank_corners(last)) != last) ok = false;
        CHECK(ok);
    }
    {
        bool ok = true;
        for (u64 i = 0; i < kEdge6TableSize; i += 4999)
            if (edge6_index(unrank_edges6(static_cast<u32>(i))) != i) ok = false;
        const u32 last = kEdge6TableSize - 1;
        if (edge6_index(unrank_edges6(last)) != last) ok = false;
        CHECK(ok);
    }

    // Projection property that the table builder relies on: the index after a move depends only on
    // the tracked pieces, so moving the "don't care" fill must give the same child index.
    u32 s = 777;
    Cube c = identity();
    bool ok = true;
    for (int i = 0; i < 20000; ++i) {
        c = apply_move(c, static_cast<int>(lcg(s) % kNumMoves));
        const int m = static_cast<int>(lcg(s) % kNumMoves);
        const Cube child = apply_move(c, m);
        const Cube cproj = unrank_corners(corner_index(c));
        const Cube eproj = unrank_edges6(edge6_index(c));
        if (corner_index(apply_move(cproj, m)) != corner_index(child)) ok = false;
        if (edge6_index(apply_move(eproj, m)) != edge6_index(child)) ok = false;
    }
    CHECK(ok);
}

int main() {
    test_moves();
    test_rank_arrangement();
    test_twist_and_flip();
    test_indices();
    return report();
}
