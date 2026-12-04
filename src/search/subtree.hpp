// subtree.hpp - iterative (explicit-stack) depth-first search of one subtree, host AND device.
//
// This is the function every GPU thread runs on a work item. It is written as a pure
// __host__ __device__ function so the identical code is tested on the CPU against the recursive
// reference (tests/test_subtree_cpu.cpp); the GPU adds only scheduling around it.
//
// Semantics match ida_cpu.hpp exactly: a node is "entered" (counted) once, its heuristic is
// evaluated, a solved node ends the search, a node with g + max(h,1) > threshold is cut, and
// otherwise its children are tried in move-id order. Same order, same counts, same first solution.
#pragma once

#include "cube/canonical.hpp"
#include "search/heuristic.hpp"
#include "search/types.hpp"

namespace cubegpu {

constexpr u64 kStopCheckMask = 0x3FFF;  // poll the stop predicate every 16384 nodes

// Searches the subtree rooted at `item` with cost limit `threshold`.
//   move_cubes : the 18 move cubes (kMoves.m on the host, __constant__ memory on the device)
//   counter    : receives count(g) for every node entered
//   stop       : polled periodically; if it returns true the search is abandoned (returns false)
// Returns true and fills `out` (full path from the root, prefix included) iff the solved cube was
// reached within the threshold.
template <class Policy, class Counter, class Stop>
CUBEGPU_HD bool search_subtree(const PatternTables& tables, const Cube* move_cubes,
                               const WorkItem& item, int threshold, Counter& counter,
                               const Stop& stop, SolutionPath& out) {
    struct Frame {
        Cube state;
        u32 untried;   // moves not yet tried from this node (bit i = move i)
        u8 last_face;
    };
    Frame stack[kMaxSolveDepth + 2];
    u8 taken[kMaxSolveDepth + 2];  // taken[l] = move played from level l to level l + 1

    const int g0 = item.g;
    int level = 0;
    stack[0].state = item.state;
    stack[0].last_face = item.last_face;
    bool arrived = true;  // true when the node at `level` is new and still has to be evaluated

    for (;;) {
        if (arrived) {
            arrived = false;
            const int g = g0 + level;
            counter.count(g);
            if ((counter.total & kStopCheckMask) == 0 && stop()) return false;

            // Same rule as ida_cpu.hpp (a node is cut iff g + max(h,1) > threshold; a solved node
            // ends the search), written so that h itself is never needed: with budget = threshold - g,
            // "h > budget" is answered by exceeds(), which stops at the first lookup that proves it.
            const int budget = threshold - g;
            bool cut = Policy::exceeds(tables, stack[level].state, budget);
            if (!cut) {
                if (equal(stack[level].state, identity())) {
                    out.length = g;
                    for (int i = 0; i < g0; ++i)
                        out.moves[i] = static_cast<u8>((item.prefix >> (kMovePackBits * i)) & 31u);
                    for (int i = 0; i < level; ++i) out.moves[g0 + i] = taken[i];
                    return true;
                }
                cut = budget < 1;  // not solved and no moves left
                if (!cut && tail_applies(tables, budget)) {
                    // Tail table: this node is solved within `budget` moves or it is dead; either way it
                    // is not expanded.
                    u32 info = 0;
                    if (tail_solves(tables, stack[level].state, budget, info)) {
                        out.length = g;
                        for (int i = 0; i < g0; ++i)
                            out.moves[i] = static_cast<u8>((item.prefix >> (kMovePackBits * i)) & 31u);
                        for (int i = 0; i < level; ++i) out.moves[g0 + i] = taken[i];
                        append_tail(out, info);
                        return true;
                    }
                    cut = true;
                }
            }
            if (cut) {  // go back to the parent
                if (level == 0) return false;
                --level;
                continue;
            }
            if (kLastLevelShortcut && budget == 1) {
                // One move left: a child (budget 0) survives only if it is the solved cube, i.e. iff
                // this node equals the inverse of the move. Children are counted, not evaluated.
                u32 moves = allowed_moves(stack[level].last_face);
                while (moves != 0) {
                    const int move = lowest_set_bit(moves);
                    moves &= moves - 1u;
                    counter.count(g + 1);
                    if (equal(stack[level].state, move_cubes[inverse_move(move)])) {
                        out.length = g + 1;
                        for (int i = 0; i < g0; ++i)
                            out.moves[i] = static_cast<u8>((item.prefix >> (kMovePackBits * i)) & 31u);
                        for (int i = 0; i < level; ++i) out.moves[g0 + i] = taken[i];
                        out.moves[g] = static_cast<u8>(move);
                        return true;
                    }
                }
                if (level == 0) return false;
                --level;
                continue;
            }
            stack[level].untried = allowed_moves(stack[level].last_face);
        }

        const u32 mask = stack[level].untried;
        if (mask == 0) {  // all children done: go back to the parent
            if (level == 0) return false;
            --level;
            continue;
        }
        const int move = lowest_set_bit(mask);
        stack[level].untried = mask & (mask - 1u);
        taken[level] = static_cast<u8>(move);
        stack[level + 1].state = apply_move(stack[level].state, move_cubes[move]);
        stack[level + 1].last_face = static_cast<u8>(next_face(move));
        ++level;
        arrived = true;
    }
}

}  // namespace cubegpu
