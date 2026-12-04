// lab_heuristics.hpp - heuristic variants for the CPU "heuristic lab" (tools/heuristic_lab.cpp).
//
// Every variant is the max over several lookups, each a valid lower bound on the true distance:
//   C(s)      corner table, state s            C(s^-1)   same table on the inverse state
//   E0(s)     edge set S0  = UR UF UL UB DR DF E0c(s)    edge set S0c = DL DB FR FL BL BR (own table)
//   E1(s)     edge set S1  = UR UF UL UB FR FL E1c(s)    edge set S1c (own table, for validation)
//   E1(mirror_central(s))   S1 table answering for S1c through the central-inversion symmetry
// Because the distance to solved is the same for s, s^-1 and mirror_central(s), a lookup in any table
// with any of these states is admissible. Experimental code: no performance work, no device version.
#pragma once

#include "cube/symmetry.hpp"
#include "pdb/edge_set.hpp"

namespace cubegpu {

struct LabTables {
    const u8* corners;  // 8 corners
    const u8* e0;       // S0  (the original 6-edge table)
    const u8* e0c;      // S0c
    const u8* e1;       // S1
    const u8* e1c;      // S1c
};

namespace lab {

inline u8 vmax(u8 a, u8 b) { return a > b ? a : b; }

inline u8 C(const LabTables& t, const Cube& c) { return t.corners[corner_index(c)]; }
inline u8 E0(const LabTables& t, const Cube& c) { return t.e0[edge6_index(c)]; }
inline u8 E0c(const LabTables& t, const Cube& c) { return t.e0c[edge_set_index(c, kSetS0c)]; }
inline u8 E1(const LabTables& t, const Cube& c) { return t.e1[edge_set_index(c, kSetS1)]; }
inline u8 E1c(const LabTables& t, const Cube& c) { return t.e1c[edge_set_index(c, kSetS1c)]; }

}  // namespace lab

// Each policy: kName, kLookups (table lookups per evaluation), kTables (tables held in memory).
struct LabBaseline {  // what the solver uses today: corners + S0
    static constexpr const char* kName = "corners + S0 (current)";
    static constexpr int kLookups = 2, kTables = 2;
    static u8 eval(const LabTables& t, const Cube& c) { return lab::vmax(lab::C(t, c), lab::E0(t, c)); }
};
struct LabS1Only {  // does the choice of edge set matter?
    static constexpr const char* kName = "corners + S1";
    static constexpr int kLookups = 2, kTables = 2;
    static u8 eval(const LabTables& t, const Cube& c) { return lab::vmax(lab::C(t, c), lab::E1(t, c)); }
};
struct LabInverseS0 {  // current tables, also looked up on the inverse state
    static constexpr const char* kName = "corners + S0, + inverse lookups";
    static constexpr int kLookups = 4, kTables = 2;
    static u8 eval(const LabTables& t, const Cube& c) {
        const Cube inv = invert(c);
        return lab::vmax(lab::vmax(lab::C(t, c), lab::C(t, inv)), lab::vmax(lab::E0(t, c), lab::E0(t, inv)));
    }
};
struct LabS1Sym {  // the complement of S1 through the symmetry: no extra table
    static constexpr const char* kName = "corners + S1 + S1c via symmetry";
    static constexpr int kLookups = 3, kTables = 2;
    static u8 eval(const LabTables& t, const Cube& c) {
        return lab::vmax(lab::C(t, c), lab::vmax(lab::E1(t, c), lab::E1(t, mirror_central(c))));
    }
};
struct LabS1Sep {  // same bound with a separate table for S1c: must give exactly the same nodes as LabS1Sym
    static constexpr const char* kName = "corners + S1 + S1c (own table)";
    static constexpr int kLookups = 3, kTables = 3;
    static u8 eval(const LabTables& t, const Cube& c) {
        return lab::vmax(lab::C(t, c), lab::vmax(lab::E1(t, c), lab::E1c(t, c)));
    }
};
struct LabTwoTablesS0 {  // Korf-style: first and last six edges as two separate tables
    static constexpr const char* kName = "corners + S0 + S0c (two tables)";
    static constexpr int kLookups = 3, kTables = 3;
    static u8 eval(const LabTables& t, const Cube& c) {
        return lab::vmax(lab::C(t, c), lab::vmax(lab::E0(t, c), lab::E0c(t, c)));
    }
};
struct LabS1SymCornerInv {  // symmetry trick plus the corner table on the inverse state
    static constexpr const char* kName = "S1 sym + corner inverse";
    static constexpr int kLookups = 4, kTables = 2;
    static u8 eval(const LabTables& t, const Cube& c) {
        return lab::vmax(lab::vmax(lab::C(t, c), lab::C(t, invert(c))),
                         lab::vmax(lab::E1(t, c), lab::E1(t, mirror_central(c))));
    }
};
struct LabS1SymInverse {  // everything: both states (s and s^-1), corners and both edge halves
    static constexpr const char* kName = "S1 sym + inverse lookups (all)";
    static constexpr int kLookups = 6, kTables = 2;
    static u8 eval(const LabTables& t, const Cube& c) {
        const Cube inv = invert(c);
        const u8 a = lab::vmax(lab::C(t, c), lab::C(t, inv));
        const u8 b = lab::vmax(lab::E1(t, c), lab::E1(t, mirror_central(c)));
        const u8 d = lab::vmax(lab::E1(t, inv), lab::E1(t, mirror_central(inv)));
        return lab::vmax(a, lab::vmax(b, d));
    }
};
struct LabTwoTablesInverse {  // upper reference: two separate tables, all lookups on s and s^-1
    static constexpr const char* kName = "S0 + S0c (two tables) + inverse";
    static constexpr int kLookups = 6, kTables = 3;
    static u8 eval(const LabTables& t, const Cube& c) {
        const Cube inv = invert(c);
        const u8 a = lab::vmax(lab::C(t, c), lab::C(t, inv));
        const u8 b = lab::vmax(lab::E0(t, c), lab::E0c(t, c));
        const u8 d = lab::vmax(lab::E0(t, inv), lab::E0c(t, inv));
        return lab::vmax(a, lab::vmax(b, d));
    }
};

}  // namespace cubegpu
