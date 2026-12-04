// warp_search.hpp - cooperative depth-first search: a GROUP of lanes searches ONE path together.
//
// The per-thread search (subtree.hpp) lets every thread walk its own subtree. Inside a warp those
// threads are in different states at the same moment (evaluating, backtracking, cut after one table
// lookup or after five), so on average only about 7 of 32 lanes do useful work, and every thread
// keeps ~1.3 KB of cube states in local memory.
//
// Here the lanes split the work of ONE node instead. The node at the top of the stack is "expanded":
//   * lane j takes the j-th allowed move, applies it, and runs the cut test on the child
//     (lane_enter_child): every lane does the same kind of work;
//   * the group votes (ballot): which children survive, and is any child the solved cube;
//   * the survivors are visited depth-first, lowest move first, from ONE stack per group
//     (GroupStack, in shared memory on the GPU, 32x smaller than one stack per thread).
// A node is "entered" (counted, evaluated) exactly when it is a child of an expanded node, so the
// tree and the node counts of every complete iteration equal the reference search. The one
// difference: a solved child is found when its PARENT is expanded, i.e. possibly before earlier
// siblings' subtrees were searched, so the final iteration may stop earlier and report a different
// (equally optimal) solution.
//
// Everything below is __host__ __device__ and group-size agnostic except for the lane count. Control
// flow is identical in all lanes of a group (uniform), only lane_enter_child differs per lane. A CPU
// emulation (emulate_group_search, runs the lanes one after another) shares all of it, so the logic
// is tested on the CPU; the GPU kernel (gpu_solver.cuh) only adds ballots, shared memory and syncs.
//
// Limits: a node must have at most kGroupLanes allowed moves, which holds for every node except the
// root (last_face == kNoFace, 18 moves). Items must therefore have depth >= 1.
#pragma once

#include "cube/canonical.hpp"
#include "search/delta_tables.hpp"
#include "search/heuristic.hpp"
#include "search/packed_cube.hpp"
#include "search/types.hpp"

namespace cubegpu {

constexpr int kGroupLanes = 16;                 // lanes cooperating on one search path
constexpr int kStackLevels = kMaxSolveDepth + 2;
constexpr int kLaneFaces = kNoFace + 1;         // last_face values 0..5 and kNoFace
constexpr u8 kNoLaneMove = 0xFF;

// The move lane `lane` tries after a move on `face`: the lane-th allowed move in increasing id order
// (the order the reference search visits them), or kNoLaneMove if the node has fewer moves.
CUBEGPU_HD inline u8 lane_move_entry(int face, int lane) {
    const u32 mask = allowed_moves(face);
    int seen = 0;
    for (int move = 0; move < kNumMoves; ++move) {
        if (!(mask & (1u << move))) continue;
        if (seen == lane) return static_cast<u8>(move);
        ++seen;
    }
    return kNoLaneMove;
}

// Table lane_moves[face * kGroupLanes + lane] (device code keeps a copy in shared memory).
inline void fill_lane_moves(u8 (&table)[kLaneFaces * kGroupLanes]) {
    for (int i = 0; i < kLaneFaces * kGroupLanes; ++i)
        table[i] = lane_move_entry(i / kGroupLanes, i % kGroupLanes);
}

// The search stack of one group (shared memory on the GPU). `State` is the node representation: Cube,
// or PackedCube for the child-delta search.
template <class State>
struct GroupStack {
    State state[kStackLevels];  // the node at each level
    u32 alive[kStackLevels];   // survivors of that node still to visit (bit j = lane j's child)
    u8 taken[kStackLevels];    // move played from level l to level l + 1
    u8 face[kStackLevels];     // last_face of the node at level l
};

// ----------------------------------------------------------------------------- per-lane work ---
struct LaneVerdict {
    bool valid;    // this lane has a move
    bool survive;  // the child is not cut (and not solved): its own children must be explored
    bool solved;   // the child is the solved cube, or the tail table solves it (see `tail`)
    u32 tail;      // tail-table info of the solving moves below the child (0 = none)
};

// Enters one child: same rule as the reference ("cut iff g + max(h,1) > threshold", a solved node
// ends the search), through exceeds(): budget_child = threshold - g_child.
// A child with budget 0 survives only if it is the solved cube; with the last-level shortcut that is
// answered by one comparison, parent == inverse(move), without applying the move or reading a table.
template <class Policy>
CUBEGPU_HD LaneVerdict lane_enter_child(const PatternTables& tables, const Cube& parent,
                                        const Cube* move_cubes, int move, int budget_child) {
    LaneVerdict v{true, false, false, 0u};
    const bool tail = tail_applies(tables, budget_child);
    if (kLastLevelShortcut && !tail && budget_child < 1) {
        v.solved = equal(parent, move_cubes[inverse_move(move)]);
        return v;
    }
    const Cube child = apply_move(parent, move_cubes[move]);
    if (Policy::exceeds(tables, child, budget_child)) return v;
    if (equal(child, identity())) {
        v.solved = true;
        return v;
    }
    if (tail) {  // decided by the tail table: solved within the budget, or dead
        v.solved = tail_solves(tables, child, budget_child, v.tail);
        return v;
    }
    v.survive = budget_child >= 1;
    return v;
}

// Same verdict as lane_enter_child, from the parent's delta entries (delta_tables.hpp): no move is
// applied and no table is read per child. A child that is not cut is the solved cube iff the parent
// equals the inverse of the move; that comparison is only made for a child whose corner value is 0
// (the solved cube's), which almost never happens.
CUBEGPU_HD inline LaneVerdict lane_enter_child_delta(const ParentEntries& entries, const PackedCube& parent,
                                                      const PackedMove* packed_moves, int move, int budget_child) {
    LaneVerdict v{true, false, false, 0u};
    if (child_exceeds(entries, move, budget_child)) return v;
    if (delta_value(entries.corners) + delta_step(entries.corners, move) == 0 &&
        packed_equal(parent, packed_moves[inverse_move(move)].cube)) {
        v.solved = true;
        return v;
    }
    v.survive = budget_child >= 1;
    return v;
}

// ----------------------------------------------------------------------------- group control ---
enum class ItemEntry { Cut, Solved, Live };

struct ItemVerdict {
    ItemEntry entry;
    u32 tail;  // tail-table info when Solved by the table (0 otherwise)
};

// Enters the work item itself (it is a node of the tree too).
template <class Policy>
CUBEGPU_HD ItemVerdict enter_item(const PatternTables& tables, const WorkItem& item, int threshold) {
    const int budget = threshold - item.g;
    if (Policy::exceeds(tables, item.state, budget)) return {ItemEntry::Cut, 0u};
    if (equal(item.state, identity())) return {ItemEntry::Solved, 0u};
    if (budget < 1) return {ItemEntry::Cut, 0u};
    if (tail_applies(tables, budget)) {
        u32 info = 0;
        if (tail_solves(tables, item.state, budget, info)) return {ItemEntry::Solved, info};
        return {ItemEntry::Cut, 0u};
    }
    return {ItemEntry::Live, 0u};
}

// Where the group is: the node being expanded and the survivors still to visit at each level.
template <class State>
struct Cursor {
    int level;
    u32 alive;  // survivors of the node at `level` not yet visited
    int face;
    State state;
};

// Moves to the next node to expand: the lowest unvisited survivor of the current node, or, when
// there is none, of the nearest ancestor that has one. Returns false when the item is exhausted.
// `apply(state, move)` returns the child. All lanes call it with identical arguments; only `leader`
// writes the stack, `sync` makes the writes visible to the whole group (it is __syncwarp(group mask)
// on the GPU, a no-op on the CPU).
template <class State, class Apply, class Sync>
CUBEGPU_HD bool advance(GroupStack<State>& st, Cursor<State>& c, const Apply& apply, const u8* lane_moves,
                        bool leader, const Sync& sync) {
    for (;;) {
        if (c.alive != 0) {
            const int lane = lowest_set_bit(c.alive);
            c.alive &= c.alive - 1u;
            const int move = lane_moves[c.face * kGroupLanes + lane];
            // The source is the stack's copy of the node (identical to c.state): the cube's move
            // tables are indexed with run-time values, which is fine in shared memory but would force
            // c.state itself into local memory.
            const State child = apply(st.state[c.level], move);
            if (leader) {
                st.alive[c.level] = c.alive;
                st.taken[c.level] = static_cast<u8>(move);
                st.state[c.level + 1] = child;
                st.face[c.level + 1] = static_cast<u8>(next_face(move));
            }
            ++c.level;
            c.face = next_face(move);
            c.state = child;
            c.alive = 0;
            sync();  // the leader's writes are visible before anyone reads them
            return true;
        }
        if (c.level == 0) return false;
        --c.level;
        c.alive = st.alive[c.level];
        c.face = st.face[c.level];
        c.state = st.state[c.level];
        sync();  // everyone has read before the leader overwrites the slot
    }
}

// The full path when lane `lane` finds the solved cube among the children of the node at `level`.
template <class State>
CUBEGPU_HD inline SolutionPath solution_path(const WorkItem& item, const GroupStack<State>& st, int level,
                                             int last_move) {
    SolutionPath p = path_of(item);
    for (int i = 0; i < level; ++i) p.moves[item.g + i] = st.taken[i];
    p.moves[item.g + level] = static_cast<u8>(last_move);
    p.length = item.g + level + 1;
    return p;
}

// ------------------------------------------------------------------------------ CPU emulation ---
// The group algorithm with the lanes run one after another. `counter.count(g)` is called once per
// node entered. Returns true and fills `out` iff the solved cube was reached within the threshold.
//   prepare(state)                      -> per-node data shared by the lanes (the delta entries, or nothing)
//   judge(prepared, state, move, budget) -> LaneVerdict of the child reached by `move`
//   apply(state, move)                  -> the child state
// The item is entered (counted, evaluated) by the caller's `entry`.
template <class State, class Counter, class Prepare, class Judge, class Apply>
bool emulate_walk(const WorkItem& item, const State& root, const ItemVerdict& entered, int threshold,
                  Counter& counter, SolutionPath& out, const Prepare& prepare, const Judge& judge,
                  const Apply& apply) {
    u8 lane_moves[kLaneFaces * kGroupLanes];
    fill_lane_moves(lane_moves);
    GroupStack<State> st;
    const int g0 = item.g;

    switch (entered.entry) {
        case ItemEntry::Solved:
            out = path_of(item);
            append_tail(out, entered.tail);
            return true;
        case ItemEntry::Cut: return false;
        case ItemEntry::Live: break;
    }
    st.state[0] = root;
    st.face[0] = item.last_face;
    Cursor<State> cur{0, 0, item.last_face, root};
    const auto no_sync = [] {};

    for (;;) {
        u32 survive = 0, solved = 0;
        u32 tails[kGroupLanes] = {};
        const auto prepared = prepare(cur.state);
        for (int lane = 0; lane < kGroupLanes; ++lane) {
            const u8 move = lane_moves[cur.face * kGroupLanes + lane];
            if (move == kNoLaneMove) continue;
            counter.count(g0 + cur.level + 1);
            const int budget_child = threshold - (g0 + cur.level + 1);
            const LaneVerdict v = judge(prepared, cur.state, move, budget_child);
            survive |= static_cast<u32>(v.survive) << lane;
            solved |= static_cast<u32>(v.solved) << lane;
            tails[lane] = v.tail;
        }
        if (solved != 0) {
            const int lane = lowest_set_bit(solved);
            out = solution_path(item, st, cur.level, lane_moves[cur.face * kGroupLanes + lane]);
            append_tail(out, tails[lane]);
            return true;
        }
        cur.alive = survive;
        if (!advance(st, cur, apply, lane_moves, true, no_sync)) return false;
    }
}

// The group search on Cube states, with the policy's own lookups (or the tail table).
template <class Policy, class Counter>
bool emulate_group_search(const PatternTables& tables, const Cube* move_cubes, const WorkItem& item,
                          int threshold, Counter& counter, SolutionPath& out) {
    counter.count(item.g);
    const ItemVerdict entered = enter_item<Policy>(tables, item, threshold);
    const auto prepare = [](const Cube&) { return 0; };
    const auto judge = [&](int, const Cube& state, int move, int budget_child) {
        return lane_enter_child<Policy>(tables, state, move_cubes, move, budget_child);
    };
    const auto apply = [&](const Cube& state, int move) { return apply_move(state, move_cubes[move]); };
    return emulate_walk<Cube>(item, item.state, entered, threshold, counter, out, prepare, judge, apply);
}

// The same search on PackedCube states with the child-delta tables (tables.delta_* must be set; the
// policy is HeuristicS1Sym). `packed_moves` = build_packed_moves(move_cubes).
template <class Policy, class Counter>
bool emulate_group_search_delta(const PatternTables& tables, const PackedMove* packed_moves,
                                const WorkItem& item, int threshold, Counter& counter, SolutionPath& out) {
    counter.count(item.g);
    const ItemVerdict entered = enter_item<Policy>(tables, item, threshold);
    const auto prepare = [&](const PackedCube& state) { return parent_entries(tables, state); };
    const auto judge = [&](const ParentEntries& entries, const PackedCube& state, int move, int budget_child) {
        return lane_enter_child_delta(entries, state, packed_moves, move, budget_child);
    };
    const auto apply = [&](const PackedCube& state, int move) { return packed_apply(state, packed_moves[move]); };
    return emulate_walk<PackedCube>(item, pack(item.state), entered, threshold, counter, out, prepare, judge, apply);
}

}  // namespace cubegpu
