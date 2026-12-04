// cube.hpp - cubie-level model of the 3x3x3: value type, composition, the 18 HTM moves.
//
// Conventions (see README):
//   * cp[slot] = piece   : which corner piece sits in each corner slot (0..7)
//   * co[slot] = twist   : twist of the corner in that slot (0..2)
//   * ep[slot] = piece   : which edge piece sits in each edge slot (0..11)
//   * eo[slot] = flip    : flip of the edge in that slot (0..1)
// A move is itself a Cube (the effect of the move applied to the solved cube).
// Everything here is a pure function on plain-old-data values.
#pragma once

#include "common.hpp"

namespace cubegpu {

enum Corner : u8 { URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB };
enum Edge : u8 { UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR };

struct Cube {
    u8 cp[8];
    u8 co[8];
    u8 ep[12];
    u8 eo[12];
};

constexpr int kNumCorners = 8;
constexpr int kNumEdges   = 12;

CUBEGPU_HD constexpr Cube identity() {
    Cube c{};
    for (int i = 0; i < kNumCorners; ++i) { c.cp[i] = static_cast<u8>(i); c.co[i] = 0; }
    for (int i = 0; i < kNumEdges; ++i)   { c.ep[i] = static_cast<u8>(i); c.eo[i] = 0; }
    return c;
}

// compose(a, b) = the cube obtained by doing `a` first, then `b`.
CUBEGPU_HD constexpr Cube compose(const Cube& a, const Cube& b) {
    Cube r{};
    for (int i = 0; i < kNumCorners; ++i) {
        r.cp[i] = a.cp[b.cp[i]];
        r.co[i] = static_cast<u8>((a.co[b.cp[i]] + b.co[i]) % 3);
    }
    for (int i = 0; i < kNumEdges; ++i) {
        r.ep[i] = a.ep[b.ep[i]];
        r.eo[i] = static_cast<u8>((a.eo[b.ep[i]] + b.eo[i]) & 1);
    }
    return r;
}

CUBEGPU_HD constexpr bool equal(const Cube& a, const Cube& b) {
    for (int i = 0; i < kNumCorners; ++i)
        if (a.cp[i] != b.cp[i] || a.co[i] != b.co[i]) return false;
    for (int i = 0; i < kNumEdges; ++i)
        if (a.ep[i] != b.ep[i] || a.eo[i] != b.eo[i]) return false;
    return true;
}

// Parity of a permutation of n elements (0 = even, 1 = odd), by inversion count.
CUBEGPU_HD constexpr int perm_parity(const u8* p, int n) {
    int inv = 0;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (p[i] > p[j]) ++inv;
    return inv & 1;
}

// A cube is physically reachable iff these three invariants hold.
CUBEGPU_HD constexpr bool is_valid(const Cube& c) {
    int twist = 0, flip = 0;
    for (int i = 0; i < kNumCorners; ++i) twist += c.co[i];
    for (int i = 0; i < kNumEdges; ++i)   flip += c.eo[i];
    return twist % 3 == 0 && flip % 2 == 0 &&
           perm_parity(c.cp, kNumCorners) == perm_parity(c.ep, kNumEdges);
}

// ---------------------------------------------------------------- moves ---
// Faces in order U, R, F, D, L, B (ids 0..5).
// Move id = face * 3 + k, with k = 0: clockwise quarter, 1: half turn, 2: counter-clockwise.
constexpr int kNumFaces = 6;
constexpr int kNumMoves = 18;

CUBEGPU_HD constexpr int face_of(int move) { return move / 3; }
CUBEGPU_HD constexpr int axis_of(int move) { return (move / 3) % 3; }  // U/D=0, R/L=1, F/B=2

// The move that undoes `move`: clockwise <-> counter-clockwise, half turn is its own inverse.
CUBEGPU_HD constexpr int inverse_move(int move) { return face_of(move) * 3 + (2 - move % 3); }

// Quarter-turn generators for the six faces (clockwise, looking at the face).
inline constexpr Cube kFaceU = {
    {UBR, URF, UFL, ULB, DFR, DLF, DBL, DRB}, {0, 0, 0, 0, 0, 0, 0, 0},
    {UB, UR, UF, UL, DR, DF, DL, DB, FR, FL, BL, BR}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
inline constexpr Cube kFaceR = {
    {DFR, UFL, ULB, URF, DRB, DLF, DBL, UBR}, {2, 0, 0, 1, 1, 0, 0, 2},
    {FR, UF, UL, UB, BR, DF, DL, DB, DR, FL, BL, UR}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
inline constexpr Cube kFaceF = {
    {UFL, DLF, ULB, UBR, URF, DFR, DBL, DRB}, {1, 2, 0, 0, 2, 1, 0, 0},
    {UR, FL, UL, UB, DR, FR, DL, DB, UF, DF, BL, BR}, {0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0}};
inline constexpr Cube kFaceD = {
    {URF, UFL, ULB, UBR, DLF, DBL, DRB, DFR}, {0, 0, 0, 0, 0, 0, 0, 0},
    {UR, UF, UL, UB, DF, DL, DB, DR, FR, FL, BL, BR}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
inline constexpr Cube kFaceL = {
    {URF, ULB, DBL, UBR, DFR, UFL, DLF, DRB}, {0, 1, 2, 0, 0, 2, 1, 0},
    {UR, UF, BL, UB, DR, DF, FL, DB, FR, UL, DL, BR}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
inline constexpr Cube kFaceB = {
    {URF, UFL, UBR, DRB, DFR, DLF, ULB, DBL}, {0, 0, 1, 2, 0, 0, 2, 1},
    {UR, UF, UL, BR, DR, DF, DL, BL, FR, FL, UB, DB}, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1}};

struct MoveTable {
    Cube m[kNumMoves];
};

constexpr MoveTable build_move_table() {
    const Cube base[kNumFaces] = {kFaceU, kFaceR, kFaceF, kFaceD, kFaceL, kFaceB};
    MoveTable t{};
    for (int f = 0; f < kNumFaces; ++f) {
        Cube p = base[f];
        t.m[f * 3 + 0] = p;
        p = compose(p, base[f]);
        t.m[f * 3 + 1] = p;
        p = compose(p, base[f]);
        t.m[f * 3 + 2] = p;
    }
    return t;
}

inline constexpr MoveTable kMoves = build_move_table();

// Applying a move given as a cube. Device code uses these overloads and passes the move cube from
// __constant__ memory, because the host constexpr table kMoves is not visible on the device.
CUBEGPU_HD constexpr Cube apply_move(const Cube& c, const Cube& m) {
    return compose(c, m);
}

// Host convenience: look the move up in kMoves by id.
constexpr Cube apply_move(const Cube& c, int move) {
    return apply_move(c, kMoves.m[move]);
}

// Same as apply_move but only updates the corners (edges are copied unchanged).
// Cheaper when only a corner pattern is being tracked, e.g. in the corner table builder.
CUBEGPU_HD constexpr Cube apply_move_corners(const Cube& c, const Cube& m) {
    Cube r = c;
    for (int i = 0; i < kNumCorners; ++i) {
        r.cp[i] = c.cp[m.cp[i]];
        r.co[i] = static_cast<u8>((c.co[m.cp[i]] + m.co[i]) % 3);
    }
    return r;
}

constexpr Cube apply_move_corners(const Cube& c, int move) {
    return apply_move_corners(c, kMoves.m[move]);
}

// Same as apply_move but only updates the edges (corners are copied unchanged).
CUBEGPU_HD constexpr Cube apply_move_edges(const Cube& c, const Cube& m) {
    Cube r = c;
    for (int i = 0; i < kNumEdges; ++i) {
        r.ep[i] = c.ep[m.ep[i]];
        r.eo[i] = static_cast<u8>((c.eo[m.ep[i]] + m.eo[i]) & 1);
    }
    return r;
}

constexpr Cube apply_move_edges(const Cube& c, int move) {
    return apply_move_edges(c, kMoves.m[move]);
}

}  // namespace cubegpu
