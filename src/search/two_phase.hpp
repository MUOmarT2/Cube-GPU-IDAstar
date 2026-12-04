// two_phase.hpp - a fast, NOT optimal solver (Kociemba's two-phase algorithm), host only.
//
// Used as the fallback when the optimal search is too expensive: it solves any cube in milliseconds,
// typically in 21 to 25 half-turn-metric moves.
//
// Idea: split the cube group in two. Let H = <U, D, R2, L2, F2, B2>, the cubes reachable with only those
// moves.
//   Phase 1: with all 18 moves, bring the cube INTO H, i.e. make every corner twist 0, every edge flip 0
//            and put the four middle-slice edges (FR, FL, BL, BR) back in the middle slice (any order).
//            State = (twist 3^7, flip 2^11, slice position C(12,4) = 495) - tiny, so a pruning table
//            (breadth-first distance from the goal in the coordinate space) makes this search fast.
//   Phase 2: inside H, with only the 10 moves of H, solve the cube. State = (corner permutation 8!,
//            permutation of the 8 other edges 8!, permutation of the 4 slice edges 4!).
// Each phase is an IDA* with two pruning tables, as in the optimal solver but on a much smaller space.
// The first solution is found almost immediately; we then keep looking for a shorter one (longer phase 1,
// shorter phase 2) until the time budget is used up.
//
// Move ids and the cube model are those of cube.hpp (face * 3 + k, faces U R F D L B).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

#include "cube/canonical.hpp"
#include "cube/cube.hpp"
#include "cube/notation.hpp"

namespace cubegpu {
namespace two_phase {

constexpr int kTwist = 2187, kFlip = 2048, kSlice = 495;
constexpr int kPerm8 = 40320, kPerm4 = 24;
constexpr int kPhase2Moves[10] = {0, 1, 2, 9, 10, 11, 4, 13, 7, 16};  // U U2 U' D D2 D' R2 L2 F2 B2

constexpr u32 phase2_mask() {
    u32 m = 0;
    for (int i : kPhase2Moves) m |= 1u << i;
    return m;
}
constexpr u32 kPhase2Mask = phase2_mask();

// ------------------------------------------------------------------------- coordinates ---
inline int twist_of(const Cube& c) {
    int t = 0;
    for (int i = 6; i >= 0; --i) t = t * 3 + c.co[i];
    return t;
}
inline int flip_of(const Cube& c) {
    int f = 0;
    for (int i = 10; i >= 0; --i) f = f * 2 + c.eo[i];
    return f;
}
// Lehmer rank of a permutation of 0..n-1 given as n values.
inline int perm_rank(const u8* p, int n) {
    int rank = 0;
    for (int i = 0; i < n; ++i) {
        int smaller = 0;
        for (int j = i + 1; j < n; ++j) smaller += p[j] < p[i];
        rank = rank * (n - i) + smaller;
    }
    return rank;
}
inline void perm_unrank(int rank, int n, u8* p) {
    int digits[8];
    for (int i = n - 1; i >= 0; --i) {
        digits[i] = rank % (n - i);
        rank /= (n - i);
    }
    bool used[8] = {};
    for (int i = 0; i < n; ++i) {
        int skip = digits[i];
        for (int v = 0; v < n; ++v) {
            if (used[v]) continue;
            if (skip-- == 0) { p[i] = static_cast<u8>(v); used[v] = true; break; }
        }
    }
}

struct SliceMaps {
    int index_of_mask[4096];
    int mask_of_index[kSlice];
    SliceMaps() {
        int n = 0;
        for (int m = 0; m < 4096; ++m) {
            index_of_mask[m] = -1;
            if (__builtin_popcount(m) == 4) { index_of_mask[m] = n; mask_of_index[n++] = m; }
        }
    }
};
inline const SliceMaps& slice_maps() {
    static const SliceMaps maps;
    return maps;
}
// Which slots hold a middle-slice edge (pieces FR FL BL BR = 8..11).
inline int slice_of(const Cube& c) {
    int mask = 0;
    for (int slot = 0; slot < kNumEdges; ++slot)
        if (c.ep[slot] >= 8) mask |= 1 << slot;
    return slice_maps().index_of_mask[mask];
}
constexpr int kSliceSolved = 494;  // mask 0xF00 is the last 4-subset in increasing order (checked in tests)

// ----------------------------------------------------------------------------- tables ---
struct Tables {
    std::vector<uint16_t> twist_move, flip_move, slice_move;            // [coordinate * 18 + move]
    std::vector<uint16_t> cperm_move, uperm_move, sperm_move;           // [coordinate * 10 + index in kPhase2Moves]
    std::vector<u8> prune_twist_slice, prune_flip_slice;           // phase 1
    std::vector<u8> prune_cperm_sperm, prune_uperm_sperm;          // phase 2
};

// Breadth-first distances from `goal` over pairs (a, b) with the given move tables.
inline std::vector<u8> pair_distances(const std::vector<uint16_t>& move_a, int count_a, const std::vector<uint16_t>& move_b,
                                      int count_b, int moves, int goal_a, int goal_b) {
    std::vector<u8> dist(static_cast<size_t>(count_a) * count_b, 0xFF);
    std::vector<int> frontier{goal_a * count_b + goal_b}, next;
    dist[frontier[0]] = 0;
    for (int d = 0; !frontier.empty(); ++d) {
        next.clear();
        for (int state : frontier) {
            const int a = state / count_b, b = state % count_b;
            for (int m = 0; m < moves; ++m) {
                const int ns = move_a[a * moves + m] * count_b + move_b[b * moves + m];
                if (dist[ns] == 0xFF) { dist[ns] = static_cast<u8>(d + 1); next.push_back(ns); }
            }
        }
        frontier.swap(next);
    }
    return dist;
}

inline Tables build_tables() {
    Tables t;
    const int n18 = kNumMoves, n10 = 10;
    t.twist_move.resize(kTwist * n18);
    t.flip_move.resize(kFlip * n18);
    t.slice_move.resize(kSlice * n18);
    t.cperm_move.resize(kPerm8 * n10);
    t.uperm_move.resize(kPerm8 * n10);
    t.sperm_move.resize(kPerm4 * n10);

    for (int i = 0; i < kTwist; ++i) {  // a cube with this twist (corner 7 completes the sum)
        Cube c = identity();
        int rest = i, sum = 0;
        for (int k = 0; k < 7; ++k) { c.co[k] = static_cast<u8>(rest % 3); sum += rest % 3; rest /= 3; }
        c.co[7] = static_cast<u8>((3 - sum % 3) % 3);
        for (int m = 0; m < n18; ++m) t.twist_move[i * n18 + m] = static_cast<uint16_t>(twist_of(apply_move(c, m)));
    }
    for (int i = 0; i < kFlip; ++i) {
        Cube c = identity();
        int sum = 0;
        for (int k = 0; k < 11; ++k) { c.eo[k] = static_cast<u8>((i >> k) & 1); sum += c.eo[k]; }
        c.eo[11] = static_cast<u8>(sum & 1);
        for (int m = 0; m < n18; ++m) t.flip_move[i * n18 + m] = static_cast<uint16_t>(flip_of(apply_move(c, m)));
    }
    for (int i = 0; i < kSlice; ++i) {  // slice pieces in the slots of the subset, the others in the rest
        Cube c = identity();
        const int mask = slice_maps().mask_of_index[i];
        int slice_piece = 8, other_piece = 0;
        for (int slot = 0; slot < kNumEdges; ++slot)
            c.ep[slot] = static_cast<u8>((mask >> slot) & 1 ? slice_piece++ : other_piece++);
        for (int m = 0; m < n18; ++m) t.slice_move[i * n18 + m] = static_cast<uint16_t>(slice_of(apply_move(c, m)));
    }
    for (int i = 0; i < kPerm8; ++i) {
        Cube c = identity();
        perm_unrank(i, 8, c.cp);
        Cube e = identity();
        perm_unrank(i, 8, e.ep);  // ep[0..7] permuted, slice edges in place
        for (int k = 0; k < n10; ++k) {
            const int m = kPhase2Moves[k];
            t.cperm_move[i * n10 + k] = static_cast<uint16_t>(perm_rank(apply_move(c, m).cp, 8));
            t.uperm_move[i * n10 + k] = static_cast<uint16_t>(perm_rank(apply_move(e, m).ep, 8));
        }
    }
    for (int i = 0; i < kPerm4; ++i) {
        Cube c = identity();
        u8 p[4] = {};
        perm_unrank(i, 4, p);
        for (int k = 0; k < 4; ++k) c.ep[8 + k] = static_cast<u8>(8 + p[k]);
        for (int k = 0; k < n10; ++k) {
            const Cube r = apply_move(c, kPhase2Moves[k]);
            u8 q[4];
            for (int j = 0; j < 4; ++j) q[j] = static_cast<u8>(r.ep[8 + j] - 8);
            t.sperm_move[i * n10 + k] = static_cast<uint16_t>(perm_rank(q, 4));
        }
    }
    t.prune_twist_slice = pair_distances(t.twist_move, kTwist, t.slice_move, kSlice, n18, 0, kSliceSolved);
    t.prune_flip_slice = pair_distances(t.flip_move, kFlip, t.slice_move, kSlice, n18, 0, kSliceSolved);
    t.prune_cperm_sperm = pair_distances(t.cperm_move, kPerm8, t.sperm_move, kPerm4, n10, 0, 0);
    t.prune_uperm_sperm = pair_distances(t.uperm_move, kPerm8, t.sperm_move, kPerm4, n10, 0, 0);
    return t;
}

inline const Tables& tables() {
    static const Tables t = build_tables();  // about 0.2 s, once
    return t;
}

// ----------------------------------------------------------------------------- search ---
struct Options {
    double time_budget_ms = 300.0;  // keep looking for a shorter solution this long after the first one
    int max_moves = 30;             // give up on solutions longer than this
};

namespace detail {

struct Search {
    const Tables& t;
    Cube root;
    std::chrono::steady_clock::time_point start;
    Options options;
    std::vector<int> best;       // shortest full solution so far (empty = none)
    std::vector<int> path;       // moves of the current phase-1 prefix
    int target_depth = 0;        // exact phase-1 length being enumerated
    bool timed_out = false;

    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    int limit() const { return best.empty() ? options.max_moves : static_cast<int>(best.size()) - 1; }

    // --- phase 2: IDA* over (corner perm, edge perm, slice perm) with the 10 moves of H
    bool phase2(int cperm, int uperm, int sperm, int depth, int last_face, std::vector<int>& out) const {
        const int h = std::max(t.prune_cperm_sperm[cperm * kPerm4 + sperm], t.prune_uperm_sperm[uperm * kPerm4 + sperm]);
        if (h > depth) return false;
        if (depth == 0) return true;  // h == 0 means all three coordinates are solved
        const u32 allowed = allowed_moves(last_face) & kPhase2Mask;
        for (int k = 0; k < 10; ++k) {
            const int m = kPhase2Moves[k];
            if (!(allowed & (1u << m))) continue;
            out.push_back(m);
            if (phase2(t.cperm_move[cperm * 10 + k], t.uperm_move[uperm * 10 + k], t.sperm_move[sperm * 10 + k],
                       depth - 1, face_of(m), out))
                return true;
            out.pop_back();
        }
        return false;
    }

    // A phase-1 solution is in `path`: try to finish it in phase 2 with fewer moves than `best`.
    void try_phase2() {
        const int budget = limit() - static_cast<int>(path.size());
        if (budget < 0) return;
        const Cube c = apply_moves(root, path);
        u8 slice_perm[4];
        for (int k = 0; k < 4; ++k) slice_perm[k] = static_cast<u8>(c.ep[8 + k] - 8);
        const int cperm = perm_rank(c.cp, 8), uperm = perm_rank(c.ep, 8), sperm = perm_rank(slice_perm, 4);
        const int last_face = path.empty() ? kNoFace : face_of(path.back());
        for (int depth = 0; depth <= budget; ++depth) {
            std::vector<int> tail;
            if (phase2(cperm, uperm, sperm, depth, last_face, tail)) {
                best = path;
                best.insert(best.end(), tail.begin(), tail.end());
                return;
            }
        }
    }

    // --- phase 1: all solutions of length exactly target_depth
    void phase1(int twist, int flip, int slice, int depth, int last_face) {
        if (timed_out) return;
        const int h = std::max(t.prune_twist_slice[twist * kSlice + slice], t.prune_flip_slice[flip * kSlice + slice]);
        if (h > depth) return;
        if (depth == 0) {
            // In H after exactly target_depth moves. A last move that itself belongs to H would make a
            // shorter phase 1 enough, so such paths were already tried.
            if (!path.empty() && (kPhase2Mask >> path.back()) & 1u) return;
            if (twist == 0 && flip == 0 && slice == kSliceSolved) try_phase2();
            return;
        }
        if ((++nodes & 0xFFFu) == 0 && !best.empty() && elapsed_ms() > options.time_budget_ms) { timed_out = true; return; }
        const u32 allowed = allowed_moves(last_face);
        for (int m = 0; m < kNumMoves; ++m) {
            if (!(allowed & (1u << m))) continue;
            path.push_back(m);
            phase1(t.twist_move[twist * kNumMoves + m], t.flip_move[flip * kNumMoves + m],
                   t.slice_move[slice * kNumMoves + m], depth - 1, face_of(m));
            path.pop_back();
            if (timed_out) return;
        }
    }
    unsigned long long nodes = 0;
};

}  // namespace detail

// Solves `cube` (any valid cube). Returns the moves, or an empty vector for the solved cube or an invalid
// one (check is_valid first if the difference matters).
inline std::vector<int> solve(const Cube& cube, const Options& options = {}) {
    if (!is_valid(cube) || equal(cube, identity())) return {};
    detail::Search s{tables(), cube, std::chrono::steady_clock::now(), options, {}, {}, 0, false};
    const int twist = twist_of(cube), flip = flip_of(cube), slice = slice_of(cube);
    for (int depth = 0; depth <= 12 && !s.timed_out; ++depth) {
        if (!s.best.empty() && depth >= static_cast<int>(s.best.size())) break;  // cannot improve any more
        s.target_depth = depth;
        s.phase1(twist, flip, slice, depth, kNoFace);
    }
    return s.best;
}

}  // namespace two_phase
}  // namespace cubegpu
