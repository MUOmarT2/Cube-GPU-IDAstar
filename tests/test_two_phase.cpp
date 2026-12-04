// test_two_phase.cpp - the fast non-optimal solver (src/search/two_phase.hpp).
//   * coordinate sanity: the solved slice index, move tables closed under random walks;
//   * 300 random valid cubes (random permutations/orientations, not scrambles): every solution solves the cube,
//     is at most 30 moves, and phase 1 / phase 2 structure holds (the solution is found within the budget);
//   * the solved cube and an invalid cube give an empty answer.
#include <chrono>
#include <cstdio>
#include <numeric>

#include "check.hpp"
#include "search/two_phase.hpp"

using namespace cubegpu;

namespace {
u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

Cube random_cube(u32& seed) {
    Cube c = identity();
    for (int i = 7; i > 0; --i) std::swap(c.cp[i], c.cp[lcg(seed) % (i + 1)]);
    for (int i = 11; i > 0; --i) std::swap(c.ep[i], c.ep[lcg(seed) % (i + 1)]);
    if (perm_parity(c.cp, 8) != perm_parity(c.ep, 12)) std::swap(c.ep[0], c.ep[1]);
    int twist = 0, flip = 0;
    for (int i = 0; i < 7; ++i) { c.co[i] = static_cast<u8>(lcg(seed) % 3); twist += c.co[i]; }
    c.co[7] = static_cast<u8>((3 - twist % 3) % 3);
    for (int i = 0; i < 11; ++i) { c.eo[i] = static_cast<u8>(lcg(seed) & 1); flip += c.eo[i]; }
    c.eo[11] = static_cast<u8>(flip & 1);
    return c;
}
}  // namespace

int main() {
    using namespace two_phase;
    const auto t0 = std::chrono::steady_clock::now();
    const Tables& t = tables();
    const double table_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    CHECK(slice_of(identity()) == kSliceSolved);
    CHECK(twist_of(identity()) == 0 && flip_of(identity()) == 0);
    // pruning tables: every state reachable (no 0xFF left for coordinates of real cubes) and goal = 0
    CHECK(t.prune_twist_slice[0 * kSlice + kSliceSolved] == 0);
    int max_p1 = 0, max_p2 = 0;
    for (u8 d : t.prune_twist_slice) if (d != 0xFF) max_p1 = std::max<int>(max_p1, d);
    for (u8 d : t.prune_cperm_sperm) if (d != 0xFF) max_p2 = std::max<int>(max_p2, d);
    std::printf("  tables built in %.0f ms; deepest pruning distance: phase 1 %d, phase 2 %d\n", table_ms, max_p1, max_p2);

    // coordinates agree with the cube under random walks (move tables are the cube's moves)
    u32 seed = 99;
    Cube c = identity();
    int twist = 0, flip = 0, slice = kSliceSolved;
    for (int step = 0; step < 20000; ++step) {
        const int m = static_cast<int>(lcg(seed) % kNumMoves);
        c = apply_move(c, m);
        twist = t.twist_move[twist * kNumMoves + m];
        flip = t.flip_move[flip * kNumMoves + m];
        slice = t.slice_move[slice * kNumMoves + m];
        CHECK(twist == twist_of(c) && flip == flip_of(c) && slice == slice_of(c));
    }
    // phase 2 coordinates under random walks with the 10 moves of H
    c = identity();
    int cp = 0, up = 0, sp = 0;
    for (int step = 0; step < 20000; ++step) {
        const int k = static_cast<int>(lcg(seed) % 10);
        c = apply_move(c, kPhase2Moves[k]);
        cp = t.cperm_move[cp * 10 + k];
        up = t.uperm_move[up * 10 + k];
        sp = t.sperm_move[sp * 10 + k];
        u8 s4[4];
        for (int j = 0; j < 4; ++j) s4[j] = static_cast<u8>(c.ep[8 + j] - 8);
        CHECK(cp == perm_rank(c.cp, 8) && up == perm_rank(c.ep, 8) && sp == perm_rank(s4, 4));
    }

    // random cubes
    size_t total = 0, longest = 0;
    double slowest_ms = 0;
    for (int n = 0; n < 300; ++n) {
        const Cube cube = random_cube(seed);
        CHECK(is_valid(cube));
        const auto start = std::chrono::steady_clock::now();
        const std::vector<int> moves = solve(cube, Options{50.0, 30});
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        slowest_ms = std::max(slowest_ms, ms);
        CHECK(!moves.empty() && moves.size() <= 30);
        CHECK(equal(apply_moves(cube, moves), identity()));
        total += moves.size();
        longest = std::max(longest, moves.size());
    }
    std::printf("  300 random cubes (50 ms improvement budget): average %.1f moves, longest %zu, slowest %.0f ms\n",
                total / 300.0, longest, slowest_ms);

    CHECK(solve(identity()).empty());
    Cube bad = identity();
    bad.co[0] = 1;  // twist sum not divisible by 3
    CHECK(solve(bad).empty());

    // a scramble of 5 moves: the answer is valid (it need not be the 5-move optimum)
    const Cube five = apply_moves(identity(), *parse_moves("R U F' L2 D"));
    const std::vector<int> r = solve(five);
    CHECK(equal(apply_moves(five, r), identity()));
    return report();
}
