// tail_table.hpp - every cube within k <= 5 moves of the solved cube, with its exact distance and the
// moves that solve it. Used to END the search early: a node with `budget` moves left that passes the
// heuristic cut is looked up here once. If it is in the table with distance <= budget, the solution is
// the path so far plus the stored moves; if not, no solution exists below it and it is cut. Either way
// nothing below it is expanded, so the last k levels of every IDA* iteration disappear.
//
// Sizes (half-turn metric): 1, 18, 243, 3240, 43239, 574908 states at distance 0..5; cumulative 1, 19,
// 262, 3502, 46741, 621649. The table is an open-addressing hash set (load <= 0.5) with exact keys, so
// a hit is never a false positive. Lookup works on host and device.
//
// info encoding: bits 0..2 = distance n, then n moves of 5 bits each (first move in bits 3..7): the
// moves to apply to the node, in order, to reach the solved cube.
#pragma once

#include <unordered_map>
#include <vector>

#include "cube/cube.hpp"
#include "search/types.hpp"

namespace cubegpu {

constexpr int kMaxTailDepth = 5;
constexpr u32 kTailEmpty = 0xFFFFFFFFu;

struct TailEntry {
    u64 corners;  // pack_corners(state)
    u64 edges;    // pack_edges(state)
    u32 info;     // kTailEmpty for a free slot
    u32 pad;
};

// Injective packings: 5 bits per corner (permutation 3 + twist 2), 5 bits per edge (permutation 4 + flip 1).
CUBEGPU_HD inline u64 pack_corners(const Cube& c) {
    u64 r = 0;
    for (int i = 0; i < kNumCorners; ++i)
        r |= (static_cast<u64>(c.cp[i]) | (static_cast<u64>(c.co[i]) << 3)) << (5 * i);
    return r;
}
CUBEGPU_HD inline u64 pack_edges(const Cube& c) {
    u64 r = 0;
    for (int i = 0; i < kNumEdges; ++i)
        r |= (static_cast<u64>(c.ep[i]) | (static_cast<u64>(c.eo[i]) << 4)) << (5 * i);
    return r;
}
CUBEGPU_HD inline u32 tail_hash(u64 corners, u64 edges) {
    u64 x = (corners * 0x9E3779B97F4A7C15ull) ^ (edges * 0xC2B2AE3D27D4EB4Full);
    x ^= x >> 31;
    x *= 0xD6E8FEB86659FD93ull;
    return static_cast<u32>(x >> 32);
}

CUBEGPU_HD inline int tail_length(u32 info) { return static_cast<int>(info & 7u); }
CUBEGPU_HD inline int tail_move(u32 info, int i) { return static_cast<int>((info >> (3 + 5 * i)) & 31u); }

// Looks `c` up; true and its info if it is in the table.
CUBEGPU_HD inline bool tail_find(const TailEntry* slots, u32 mask, const Cube& c, u32& info) {
    const u64 a = pack_corners(c), b = pack_edges(c);
    u32 i = tail_hash(a, b) & mask;
    for (;;) {
        const TailEntry e = slots[i];
        if (e.info == kTailEmpty) return false;
        if (e.corners == a && e.edges == b) {
            info = e.info;
            return true;
        }
        i = (i + 1) & mask;
    }
}

// Adds the stored moves to a path that ends at the node the info belongs to.
CUBEGPU_HD inline void append_tail(SolutionPath& p, u32 info) {
    const int n = tail_length(info);
    for (int i = 0; i < n; ++i) p.moves[p.length + i] = static_cast<u8>(tail_move(info, i));
    p.length += n;
}

// ------------------------------------------------------------------------------- host builder ---
struct TailTable {
    std::vector<TailEntry> slots;
    u32 mask = 0;
    int depth = 0;
    size_t states = 0;  // distinct cubes stored
};

namespace detail {
struct StateKey {
    u64 a, b;
    bool operator==(const StateKey& o) const { return a == o.a && b == o.b; }
};
struct StateKeyHash {
    size_t operator()(const StateKey& k) const { return tail_hash(k.a, k.b); }
};
}  // namespace detail

// Breadth-first search from the solved cube. A state first reached from P by move a has
// moves(state) = inverse(a), moves(P): undo a, then continue as P does.
inline TailTable build_tail_table(int depth) {
    TailTable t;
    t.depth = depth < 0 ? 0 : (depth > kMaxTailDepth ? kMaxTailDepth : depth);
    std::unordered_map<detail::StateKey, u32, detail::StateKeyHash> seen;
    std::vector<Cube> level{identity()};
    seen.emplace(detail::StateKey{pack_corners(identity()), pack_edges(identity())}, 0u);
    for (int n = 1; n <= t.depth; ++n) {
        std::vector<Cube> next;
        for (const Cube& p : level) {
            const u32 p_moves = seen.at({pack_corners(p), pack_edges(p)}) >> 3;
            for (int a = 0; a < kNumMoves; ++a) {
                const Cube s = apply_move(p, kMoves.m[a]);
                const detail::StateKey key{pack_corners(s), pack_edges(s)};
                if (seen.count(key)) continue;
                seen.emplace(key, static_cast<u32>(n) |
                                      ((static_cast<u32>(inverse_move(a)) | (p_moves << 5)) << 3));
                next.push_back(s);
            }
        }
        level = std::move(next);
    }
    t.states = seen.size();
    size_t cap = 16;
    while (cap < 2 * seen.size()) cap *= 2;
    t.slots.assign(cap, TailEntry{0, 0, kTailEmpty, 0});
    t.mask = static_cast<u32>(cap - 1);
    for (const auto& kv : seen) {
        u32 i = tail_hash(kv.first.a, kv.first.b) & t.mask;
        while (t.slots[i].info != kTailEmpty) i = (i + 1) & t.mask;
        t.slots[i] = TailEntry{kv.first.a, kv.first.b, kv.second, 0};
    }
    return t;
}

}  // namespace cubegpu
