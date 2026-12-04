// canonical.hpp - canonical move sequences: a tiny automaton that removes redundant orderings.
//
// Two rules, both depending only on the face of the previous move ("last face"):
//   1. never turn the same face twice in a row (U U2 is just U').
//   2. opposite faces commute (U D == D U), so allow only one order: the lower face id first.
//      Faces are ordered U R F D L B (ids 0..5), so U-then-D is allowed and D-then-U is not.
//
// The state is the last face (0..5) or kNoFace at the root. The effective branching factor is
// about 13.35 instead of 18. Everything here is a pure __host__ __device__ function.
#pragma once

#include "cube.hpp"

namespace cubegpu {

constexpr int kNoFace = kNumFaces;  // automaton start state: no previous move

// Bits 3f..3f+2 of a move mask are the three moves (cw, half, ccw) of face f.
CUBEGPU_HD constexpr u32 face_bits(int face) { return 7u << (3 * face); }

constexpr u32 kAllMovesMask = (1u << kNumMoves) - 1u;

// Mask of the moves that may follow a move on `last_face`.
CUBEGPU_HD constexpr u32 allowed_moves(int last_face) {
    if (last_face == kNoFace) return kAllMovesMask;
    u32 mask = kAllMovesMask & ~face_bits(last_face);
    // Rule 2: after D, L or B the opposite face (U, R, F) is forbidden, because that pair of
    // moves was already covered in the other order.
    if (last_face >= 3) mask &= ~face_bits(last_face - 3);
    return mask;
}

// Automaton transition: the new state after playing `move`.
CUBEGPU_HD constexpr int next_face(int move) { return face_of(move); }

}  // namespace cubegpu
