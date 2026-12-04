// ranking.hpp - bijections between pattern states and dense table indices.
//
//   rank_arrangement / unrank_arrangement : ordered selections of `count` distinct values out of `n`
//       (count == n gives full permutations, count < n gives partial ones).
//   corner_index / unrank_corners : 8 corners  -> [0, 88,179,840)
//   edge6_index  / unrank_edges6  : 6 edges    -> [0, 42,577,920)
//
// The unrank_* functions return a full Cube; pieces outside the pattern are filled with
// arbitrary "don't care" values (identity placement), which is harmless because the pattern
// index ignores them and moves act on tracked pieces independently of the rest.
#pragma once

#include "cube.hpp"

namespace cubegpu {

// ------------------------------------------------ generic arrangements ---

// Rank of the arrangement v[0..count) of distinct values in [0, n), n <= 32.
// Digit i = number of still-unused values below v[i]; radix of digit i is (n - i).
CUBEGPU_HD inline u32 rank_arrangement(const u8* v, int count, int n) {
    u32 used = 0, rank = 0;
    for (int i = 0; i < count; ++i) {
        const u32 x = v[i];
        const u32 digit = x - popcount32(used & ((1u << x) - 1u));
        rank = rank * static_cast<u32>(n - i) + digit;
        used |= 1u << x;
    }
    return rank;
}

// Same rank, but the arrangement is packed 4 bits per entry in a register (entry i in bits [4i, 4i+4)).
// Count and N are compile-time constants, so the loop unrolls and nothing needs an addressable array
// (on the GPU an array that is indexed with a run-time value lives in slow local memory).
template <int Count, int N>
CUBEGPU_HD inline u32 rank_arrangement_packed(u64 packed) {
    u32 used = 0, rank = 0;
CUBEGPU_UNROLL
    for (int i = 0; i < Count; ++i) {
        const u32 x = static_cast<u32>((packed >> (4 * i)) & 15u);
        const u32 digit = x - popcount32(used & ((1u << x) - 1u));
        rank = rank * static_cast<u32>(N - i) + digit;
        used |= 1u << x;
    }
    return rank;
}

// Inverse of rank_arrangement. Writes count values into out[].
CUBEGPU_HD inline void unrank_arrangement(u32 rank, int count, int n, u8* out) {
    u8 digit[kNumEdges] = {};  // count <= 12 in this project
    for (int i = count - 1; i >= 0; --i) {
        const u32 radix = static_cast<u32>(n - i);
        digit[i] = static_cast<u8>(rank % radix);
        rank /= radix;
    }
    u32 used = 0;
    for (int i = 0; i < count; ++i) {
        int skip = digit[i];
        int v = 0;
        for (;; ++v) {
            if (used & (1u << v)) continue;
            if (skip == 0) break;
            --skip;
        }
        out[i] = static_cast<u8>(v);
        used |= 1u << v;
    }
}

// ------------------------------------------------------------- corners ---
constexpr u32 kCornerPermCount  = 40320;     // 8!
constexpr u32 kCornerTwistCount = 2187;      // 3^7
constexpr u32 kCornerTableSize  = kCornerPermCount * kCornerTwistCount;  // 88,179,840

// Twist of corners 0..6 as a base-3 number (corner 7 is implied by the parity rule).
CUBEGPU_HD inline u32 corner_twist(const Cube& c) {
    u32 t = 0;
    for (int i = 6; i >= 0; --i) t = t * 3 + c.co[i];
    return t;
}

CUBEGPU_HD inline u32 corner_index(const Cube& c) {
    return rank_arrangement(c.cp, kNumCorners, kNumCorners) * kCornerTwistCount + corner_twist(c);
}

CUBEGPU_HD inline Cube unrank_corners(u32 index) {
    Cube c = identity();
    unrank_arrangement(index / kCornerTwistCount, kNumCorners, kNumCorners, c.cp);
    u32 t = index % kCornerTwistCount;
    u32 sum = 0;
    for (int i = 0; i < 7; ++i) {
        c.co[i] = static_cast<u8>(t % 3);
        sum += c.co[i];
        t /= 3;
    }
    c.co[7] = static_cast<u8>((3 - sum % 3) % 3);
    return c;
}

// --------------------------------------------------------------- edges ---
// Pattern: edge pieces 0..5 (UR, UF, UL, UB, DR, DF). Others are ignored.
constexpr int kTrackedEdges      = 6;
constexpr u32 kEdge6PlacementCount = 12u * 11 * 10 * 9 * 8 * 7;           // 665,280
constexpr u32 kEdge6FlipCount      = 1u << kTrackedEdges;                  // 64
constexpr u32 kEdge6TableSize      = kEdge6PlacementCount * kEdge6FlipCount;  // 42,577,920

// index = placementRank * 64 + flipBits, where
//   pos[piece] = slot of tracked piece, flipBits bit i = flip of tracked piece i.
CUBEGPU_HD inline u32 edge6_index(const Cube& c) {
    u8 pos[kTrackedEdges] = {};
    for (int slot = 0; slot < kNumEdges; ++slot)
        if (c.ep[slot] < kTrackedEdges) pos[c.ep[slot]] = static_cast<u8>(slot);
    u32 flips = 0;
    for (int i = 0; i < kTrackedEdges; ++i) flips |= static_cast<u32>(c.eo[pos[i]]) << i;
    return rank_arrangement(pos, kTrackedEdges, kNumEdges) * kEdge6FlipCount + flips;
}

CUBEGPU_HD inline Cube unrank_edges6(u32 index) {
    Cube c = identity();
    u8 pos[kTrackedEdges] = {};
    unrank_arrangement(index / kEdge6FlipCount, kTrackedEdges, kNumEdges, pos);
    const u32 flips = index % kEdge6FlipCount;

    bool taken[kNumEdges] = {};
    for (int i = 0; i < kTrackedEdges; ++i) {
        c.ep[pos[i]] = static_cast<u8>(i);
        c.eo[pos[i]] = static_cast<u8>((flips >> i) & 1u);
        taken[pos[i]] = true;
    }
    // Fill the remaining slots with the untracked pieces 6..11 (don't-care).
    int next = kTrackedEdges;
    for (int slot = 0; slot < kNumEdges; ++slot) {
        if (taken[slot]) continue;
        c.ep[slot] = static_cast<u8>(next++);
        c.eo[slot] = 0;
    }
    return c;
}

}  // namespace cubegpu
