// inverse_delta_check.cpp - why s1inv does not combine with the child-delta search (see README).
//   1. S1 index of (c*m)^-1 is NOT a function of (S1 index of c^-1, m): the inverse of a child is m^-1 * c^-1
//      (a LEFT multiplication), which relabels pieces, so the S1 pattern is not closed under it and there is
//      no delta table for it.
//   2. Checking the inverse when a node is expanded instead removes only ~3% of the expansions (the unit of
//      cost of the delta kernel), although it cuts the node count by 1.44x.
// Build: g++ -std=c++17 -O2 -Isrc tools/inverse_delta_check.cpp -o inverse_delta_check ; run from the repo root.
#include <cstdio>
#include <unordered_map>
#include "cube/notation.hpp"
#include "cube/canonical.hpp"
#include "pdb/table_io.hpp"
#include "search/heuristic_s1.hpp"
using namespace cubegpu;
static PatternTables T; static int thr;
static long long N3, E3, N5, E3p, E5; static bool use5;
static void dfs(const Cube& c, int g, int last) {
    const int b = thr - g;
    if (use5) ++N5; else ++N3;
    const bool ok3 = !HeuristicS1Sym::exceeds(T, c, b);
    if (!ok3) return;
    if (use5) ++E3p; 
    if (use5 && HeuristicS1Inverse::exceeds(T, c, b)) return;
    if (equal(c, identity()) || b < 1) return;
    if (use5) ++E5; else ++E3;
    u32 mask = allowed_moves(last);
    for (int m = 0; m < kNumMoves; ++m) if (mask & (1u << m)) dfs(apply_move(c, kMoves.m[m]), g + 1, next_face(m));
}
int main() {
    auto c = read_table("tables/corners.pdb", TableKind::Corners, kCornerTableSize);
    auto e = read_table("tables/edge6_s1.pdb", TableKind::Edge6S1, kEdge6TableSize);
    T = PatternTables{c->data(), e->data()};
    Cube root = apply_moves(identity(), *parse_moves("U' L2 U L F2 R' U' F' B U' L' R2 U' B L U2"));
    for (thr = 12; thr <= 13; ++thr) {
        N3=E3=N5=E3p=E5=0; use5=false; dfs(root,0,kNoFace); use5=true; dfs(root,0,kNoFace);
        std::printf("T=%d  s1sym: nodes %lld expansions %lld | s1inv tree: nodes %lld, pass-3 %lld, pass-5 (expanded) %lld\n", thr, N3, E3, N5, E3p, E5);
        std::printf("   node ratio %.2fx; hybrid expansions / delta expansions = %.2f\n", (double)N3/N5, (double)E3p/E3);
    }
    // closure test: is the S1 index of (c*m)^-1 a function of (S1 index of c^-1, m)?
    std::unordered_map<unsigned long long,u32> seen; long long coll=0, bad=0; unsigned s=1;
    auto rnd=[&]{ s=s*1664525u+1013904223u; return s>>8; };
    for (int i=0;i<400000;++i){ Cube x=identity(); for(int k=0;k<30;++k) x=apply_move(x,kMoves.m[rnd()%18]);
        u32 id = s1::edge_indices(invert(x)).direct; int m=rnd()%18; u32 ch = s1::edge_indices(invert(apply_move(x,kMoves.m[m]))).direct;
        auto key=(unsigned long long)id*32+m; auto it=seen.find(key); if(it==seen.end()) seen[key]=ch; else { ++coll; if(it->second!=ch) ++bad; } }
    std::printf("closure: %lld repeated (inverse index, move) pairs, %lld gave a different child index\n", coll, bad);
}
