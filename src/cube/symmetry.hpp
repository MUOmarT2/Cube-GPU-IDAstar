// symmetry.hpp - cube inverse and the central-inversion symmetry.
//
//   invert(c)          : the cube that undoes c, compose(c, invert(c)) == identity.
//                        d(c) == d(invert(c)) (the distance to solved is the same), so any pattern
//                        table can also be looked up with invert(c).
//
//   mirror_central(c)  : conjugation of c by the central inversion sigma (the cube symmetry that sends
//                        every piece to the opposite one: URF<->DBL, UR<->DL, FR<->BL, ...).
//                        It maps each face turn to the opposite face turned the other way
//                        (U -> D', R -> L', F -> B', half turns to half turns), so it is an
//                        automorphism of the cube group that fixes the solved cube, and therefore
//                        d(c) == d(mirror_central(c)).
//
// Why it matters for pattern tables: if T_S is the table for a set S of edges, the distance of the
// pattern sigma(S) in state c is T_S[ mirror_central(c) ]. When sigma(S) is the complement of S,
// the table for the other six edges comes for free, with no extra memory.
#pragma once

#include "cube.hpp"

namespace cubegpu {

CUBEGPU_HD constexpr Cube invert(const Cube& c) {
    Cube r{};
    for (int i = 0; i < kNumCorners; ++i) {
        r.cp[c.cp[i]] = static_cast<u8>(i);
        r.co[c.cp[i]] = static_cast<u8>((3 - c.co[i]) % 3);
    }
    for (int i = 0; i < kNumEdges; ++i) {
        r.ep[c.ep[i]] = static_cast<u8>(i);
        r.eo[c.ep[i]] = c.eo[i];
    }
    return r;
}

// Opposite corner / edge under the central inversion (indices as in the Corner and Edge enums).
inline constexpr u8 kOppositeCorner[kNumCorners] = {DBL, DRB, DFR, DLF, ULB, UBR, URF, UFL};
inline constexpr u8 kOppositeEdge[kNumEdges] = {DL, DB, DR, DF, UL, UB, UR, UF, BL, BR, FR, FL};

CUBEGPU_HD constexpr Cube mirror_central(const Cube& c) {
    Cube r{};
    for (int i = 0; i < kNumCorners; ++i) {
        const int to = kOppositeCorner[i];
        r.cp[to] = kOppositeCorner[c.cp[i]];
        r.co[to] = static_cast<u8>((3 - c.co[i]) % 3);  // a reflection reverses the twist direction
    }
    for (int i = 0; i < kNumEdges; ++i) {
        const int to = kOppositeEdge[i];
        r.ep[to] = kOppositeEdge[c.ep[i]];
        r.eo[to] = c.eo[i];
    }
    return r;
}

// The move that mirror_central maps `move` to: opposite face, opposite direction.
CUBEGPU_HD constexpr int mirror_central_move(int move) {
    const int face = move / 3, turn = move % 3;
    return ((face + 3) % 6) * 3 + (2 - turn);
}

}  // namespace cubegpu
