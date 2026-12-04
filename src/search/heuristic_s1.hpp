// heuristic_s1.hpp - corners + six edges S1 + the other six edges through the central-inversion
// symmetry (3 lookups, 2 tables in memory). Usable on host and device.
//
// S1 = {UR, UF, UL, UB, FR, FL}. The central inversion sigma maps S1 onto {DL, DB, DR, DF, BL, BR},
// the six edges S1 does not track, and the distance of a state equals the distance of its mirror
// (src/cube/symmetry.hpp). So the one S1 table answers for both halves:
//     h(c) = max( corners[c],  S1[c],  S1[mirror_central(c)] ).
//
// Here PatternTables::edge6 must hold the S1 table (edge6_s1.pdb), not the original S0 table.
//
// The two edge indices are computed in ONE pass over the 12 slots, without building the mirrored
// cube. Piece and slot tables are packed into 64-bit constants (4 bits per entry) because device code
// cannot index a host constexpr array with a run-time index.
#pragma once

#include "cube/ranking.hpp"
#include "cube/symmetry.hpp"
#include "search/heuristic.hpp"

namespace cubegpu {
namespace s1 {

// Packs twelve 4-bit values, entry i in bits [4i, 4i+4).
constexpr u64 pack12(const u8 (&v)[kNumEdges]) {
    u64 r = 0;
    for (int i = 0; i < kNumEdges; ++i) r |= static_cast<u64>(v[i]) << (4 * i);
    return r;
}
CUBEGPU_HD constexpr u32 nibble(u64 packed, int i) { return static_cast<u32>((packed >> (4 * i)) & 15u); }

constexpr u8 kUntracked = 15;
// Name of each edge piece in S1 (0..5 for tracked pieces, 15 otherwise). Order of names must match
// kSetS1 = {UR, UF, UL, UB, FR, FL}.
constexpr u8 kNameTable[kNumEdges] = {
    /*UR*/ 0, /*UF*/ 1, /*UL*/ 2, /*UB*/ 3, /*DR*/ kUntracked, /*DF*/ kUntracked,
    /*DL*/ kUntracked, /*DB*/ kUntracked, /*FR*/ 4, /*FL*/ 5, /*BL*/ kUntracked, /*BR*/ kUntracked};
constexpr u64 kName = pack12(kNameTable);
constexpr u64 kOpposite = pack12(kOppositeEdge);

// Table indices of c and of mirror_central(c) for the S1 pattern.
struct EdgeIndices {
    u32 direct;
    u32 mirrored;
};

CUBEGPU_HD inline EdgeIndices edge_indices(const Cube& c) {
    // Positions of the six tracked pieces, 4 bits each, in registers (no run-time-indexed array).
    u64 pos_d = 0, pos_m = 0;
    u32 flips_d = 0, flips_m = 0;
CUBEGPU_UNROLL
    for (int slot = 0; slot < kNumEdges; ++slot) {
        const int piece = c.ep[slot];
        const u32 name_d = nibble(kName, piece);
        if (name_d < 6) {
            pos_d |= static_cast<u64>(slot) << (4 * name_d);
            flips_d |= static_cast<u32>(c.eo[slot]) << name_d;
        }
        // In the mirrored cube, slot -> opposite(slot) holds piece opposite(piece), same flip.
        const u32 name_m = nibble(kName, static_cast<int>(nibble(kOpposite, piece)));
        if (name_m < 6) {
            pos_m |= static_cast<u64>(nibble(kOpposite, slot)) << (4 * name_m);
            flips_m |= static_cast<u32>(c.eo[slot]) << name_m;
        }
    }
    return {rank_arrangement_packed<6, kNumEdges>(pos_d) * kEdge6FlipCount + flips_d,
            rank_arrangement_packed<6, kNumEdges>(pos_m) * kEdge6FlipCount + flips_m};
}

}  // namespace s1

struct HeuristicS1Sym {
    static constexpr const char* kName = "s1sym";
    CUBEGPU_HD static u8 eval(const PatternTables& t, const Cube& c) {
        const s1::EdgeIndices e = s1::edge_indices(c);
        const u8 a = t.corners[corner_index(c)];
        const u8 b = t.edge6[e.direct];
        const u8 d = t.edge6[e.mirrored];
        const u8 m = b > d ? b : d;
        return a > m ? a : m;
    }
    CUBEGPU_HD static bool exceeds(const PatternTables& t, const Cube& c, int budget) {
        if (t.corners[corner_index(c)] > budget) return true;
        const s1::EdgeIndices e = s1::edge_indices(c);
        return t.edge6[e.direct] > budget || t.edge6[e.mirrored] > budget;
    }
};

// Five lookups: the three above, plus S1 and mirrored S1 on the INVERSE state (the inverse needs the
// same number of moves). The corner table gains nothing from the inverse (a corner pattern is the
// whole corner group, so d(g) == d(g^-1)); that lookup is deliberately left out. The lab found
// about 2.8x fewer nodes than corners + S0, against about 1.9x for HeuristicS1Sym.
struct HeuristicS1Inverse {
    static constexpr const char* kName = "s1inv";
    CUBEGPU_HD static u8 eval(const PatternTables& t, const Cube& c) {
        const s1::EdgeIndices a = s1::edge_indices(c);
        const s1::EdgeIndices b = s1::edge_indices(invert(c));
        u8 m = t.corners[corner_index(c)];
        const u8 v0 = t.edge6[a.direct], v1 = t.edge6[a.mirrored];
        const u8 v2 = t.edge6[b.direct], v3 = t.edge6[b.mirrored];
        m = m > v0 ? m : v0;
        m = m > v1 ? m : v1;
        m = m > v2 ? m : v2;
        return m > v3 ? m : v3;
    }
    // Cheapest lookups first: the inverse cube and its two indices are only computed if the
    // corner table and S1 / mirrored S1 on the cube itself did not already cut the node.
    CUBEGPU_HD static bool exceeds(const PatternTables& t, const Cube& c, int budget) {
        if (t.corners[corner_index(c)] > budget) return true;
        const s1::EdgeIndices a = s1::edge_indices(c);
        if (t.edge6[a.direct] > budget || t.edge6[a.mirrored] > budget) return true;
        const s1::EdgeIndices b = s1::edge_indices(invert(c));
        return t.edge6[b.direct] > budget || t.edge6[b.mirrored] > budget;
    }
};

}  // namespace cubegpu
