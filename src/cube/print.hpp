// print.hpp - host-only, human-readable dump of a Cube (debugging and teaching aid).
#pragma once

#include <cstdio>

#include "cube.hpp"

namespace cubegpu {

inline void print_cube(const Cube& c, const char* label) {
    static const char* const kCornerNames[8] = {"URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB"};
    static const char* const kEdgeNames[12] = {"UR", "UF", "UL", "UB", "DR", "DF",
                                               "DL", "DB", "FR", "FL", "BL", "BR"};
    std::printf("%s\n", label);
    std::printf("  slot : ");
    for (int i = 0; i < kNumCorners; ++i) std::printf("%4s ", kCornerNames[i]);
    std::printf("\n  cp   : ");
    for (int i = 0; i < kNumCorners; ++i) std::printf("%4s ", kCornerNames[c.cp[i]]);
    std::printf("\n  co   : ");
    for (int i = 0; i < kNumCorners; ++i) std::printf("%4d ", c.co[i]);
    std::printf("\n  slot : ");
    for (int i = 0; i < kNumEdges; ++i) std::printf("%3s ", kEdgeNames[i]);
    std::printf("\n  ep   : ");
    for (int i = 0; i < kNumEdges; ++i) std::printf("%3s ", kEdgeNames[c.ep[i]]);
    std::printf("\n  eo   : ");
    for (int i = 0; i < kNumEdges; ++i) std::printf("%3d ", c.eo[i]);
    std::printf("\n\n");
}

}  // namespace cubegpu
