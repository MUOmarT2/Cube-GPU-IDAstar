# CubeGPU development log

*The engineering notes written while the solver was built, milestone by milestone. Early sections describe
earlier states of the code (for example "not yet run on a GPU"); later sections supersede them. For setup and
usage see the [README](../README.md).*

An IDA* solver for the 3x3x3 Rubik's Cube, aimed at finding **optimal** solutions (at most 20 moves in the half-turn metric) as fast as possible on a single CUDA GPU, by visiting as few search nodes as possible.

> Status: milestone 1 - host-side cube model, move set, permutation ranking, and tests. No GPU code yet.

## Goals

- Optimal solutions in the **half-turn metric (HTM)**: 18 moves (`U U2 U' R R2 R' F F2 F' D D2 D' L L2 L' B B2 B'`).
- Heuristic from pattern databases (PDBs): **8 corners** and **6 edges**, with the max taken at each node.
- Search pruning: canonical move sequences (about 13.35 effective branching factor).
- Code style: immutable plain-old-data values and pure `__host__ __device__` free functions, so the same code is tested on the CPU and runs on the GPU.

## Layout

```
src/cube/common.hpp    typedefs, host/device macro, popcount
src/cube/cube.hpp      Cube value type, compose, validity check, the 18 moves
src/cube/ranking.hpp   permutation ranking, corner and 6-edge table indices
src/cube/print.hpp     host-only debug printer
src/pdb/bfs_builder.hpp     generic BFS pattern-table builder + depth histogram
src/pdb/corner_builder.hpp  8-corner table (CPU reference)
src/pdb/edge6_builder.hpp   6-edge table (CPU reference)
src/pdb/table_io.hpp        on-disk table format: validated read, atomic write
tools/build_tables.cpp      builds and saves the tables (--out, --verify, --force)
src/pdb/gpu_builder.cuh     CUDA BFS builder (traits-based, one launch per depth)
tools/gpu_build_tables.cu   GPU build + byte-for-byte comparison with the CPU files
src/cube/canonical.hpp      canonical-move automaton (about 13.35 branching)
src/cube/notation.hpp       parse and print moves ("R U2 F'")
src/search/heuristic.hpp    max(corner, 6-edge) heuristic on a PatternTables view
src/search/limits.hpp       kMaxSolveDepth, kMaxSplitDepth
src/search/types.hpp        WorkItem, SolutionPath, node counters
src/search/ida_cpu.hpp      CPU reference IDA* (policy-templated), per-depth node stats and timings
src/search/frontier.hpp     host: breadth-first frontier generation (GPU work items)
src/search/subtree.hpp      host+device: iterative explicit-stack DFS of one subtree
src/search/packed_cube.hpp  host+device: compact node state with word-wide moves and table indices (delta search)
src/search/two_phase.hpp    host: fast non-optimal solver (Kociemba two-phase), the fallback for hard cubes
src/search/hard_cube.hpp    host: the "continue the optimal search?" question and the fallback call
src/search/gpu_solver.cuh   GPU IDA*: persistent-thread kernel + host driver with per-stage timings
src/util/timer.hpp          host stopwatch
src/util/cuda_check.cuh     CUBEGPU_CUDA_CHECK
src/util/cuda_buffer.cuh    RAII device buffer and CUDA event timer
src/cube/device_moves.cuh   the 18 move cubes in __constant__ memory
tools/solve_cpu.cpp         solve a scramble from the command line (CPU)
tests/test_canonical.cpp    automaton vs pairwise rules, completeness vs unpruned BFS
tests/test_ida_cpu.cpp      optimality vs BFS depths, scramble round trips (needs ./tables)
tests/test_subtree_cpu.cpp  GPU search logic run on the CPU vs the recursive reference (needs ./tables)
tests/test_packed_cube.cpp  packed search state (moves, indices, solved test) vs the Cube model
tests/test_two_phase.cpp    two-phase solver: coordinates, 300 random cubes, invalid input
tests/test_hard_cube.cpp    the question (typed / scripted / no input) and the fallback on the superflip
tools/solve_gpu.cu          solve a scramble on the GPU with timings (--compare checks against the CPU)
tests/check.hpp        shared CHECK macro
tests/test_table_io.cpp  file format round trip and rejection tests
tests/test_cube.cpp    model, moves and ranking tests
tests/test_pdb_*.cpp   table builder tests (about 2 to 4 minutes each)
examples/demo_moves.cpp  prints the cubie arrays after R and R U
CMakeLists.txt         builds and runs the tests
```

Planned: GPU table builder and packing/storage, `src/search/` (frontier, DFS kernels), `bench/`.

## Cube representation (cubie model)

A state is the position and orientation of the 8 corner pieces and 12 edge pieces (centers never move relative to each other).

| Field | Length | Meaning | Values |
|---|---|---|---|
| `cp[slot]` | 8 | corner piece in each slot | 0-7 |
| `co[slot]` | 8 | twist of that corner | 0-2 |
| `ep[slot]` | 12 | edge piece in each slot | 0-11 |
| `eo[slot]` | 12 | flip of that edge | 0-1 |

Names: corners `URF UFL ULB UBR DFR DLF DBL DRB` = 0..7, edges `UR UF UL UB DR DF DL DB FR FL BL BR` = 0..11.

**Convention: `cp[slot] = piece` and `ep[slot] = piece`** (slot -> piece). Any code that needs piece -> slot (for example the 6-edge index) inverts explicitly.

A **move is itself a `Cube`**: the effect of that move on the solved cube. `compose(a, b)` means "do `a`, then `b`", and `apply_move(c, m) = compose(c, kMoves.m[m])`.

Move id = `face * 3 + k`, faces in order `U R F D L B`, `k` = 0 clockwise, 1 half turn, 2 counter-clockwise.

A cube is reachable only if: total corner twist is divisible by 3, total edge flip is even, and corner and edge permutation parities match. `is_valid` checks this. This leaves about 4.3 x 10^19 states.

## Ranking: states -> table indices

Tables are flat arrays, so each pattern state needs a unique index with no gaps.

**Permutation rank (Lehmer code, Horner form).** Digit `i` is the number of still-unused values smaller than `v[i]`; its radix is `n - i`.

```
rank = 0
for i in 0..count-1:
    digit = v[i] - popcount(used & ((1 << v[i]) - 1))
    rank  = rank * (n - i) + digit
    used |= 1 << v[i]
```

Example (`n = 4`): `[2, 0, 3, 1]` -> digits `2, 0, 1, 0` -> `2*6 + 0*2 + 1*1 + 0*1 = 13`. The same function ranks partial arrangements (`count < n`), which is how 6 tracked edges among 12 slots are ranked.

**Corner table**: `index = permRank(cp) * 2187 + twist`, with `twist = sum co[i] * 3^i` for `i = 0..6` (the 8th twist is implied). Size 40,320 x 2,187 = **88,179,840** entries.

**6-edge table** (tracked pieces: UR UF UL UB DR DF): `index = placementRank(pos) * 64 + flipBits`, where `pos[piece]` is the slot of each tracked piece and bit `i` of `flipBits` is its flip. Size 665,280 x 64 = **42,577,920** entries.

`unrank_corners` and `unrank_edges6` return a full `Cube` in which untracked pieces are "don't care" fill. This is valid because tracked pieces move independently of untracked ones; a test checks it.

## Corner table builder (CPU reference)

`src/pdb/corner_builder.hpp` runs a frontier-based BFS from the solved corner state: each state reached for the first time at depth `d` gets value `d`. It stores 1 byte per entry (88 MB) with no packing, so there are no read-modify-write hazards. This is the reference the GPU builder will be checked against.

Measured depth distribution (88,179,840 entries, built in about 260 s single-threaded):

| depth | states | depth | states |
|---|---|---|---|
| 0 | 1 | 6 | 1,168,516 |
| 1 | 18 | 7 | 5,402,628 |
| 2 | 243 | 8 | 20,776,176 |
| 3 | 2,874 | 9 | 45,391,616 |
| 4 | 28,000 | 10 | 15,139,616 |
| 5 | 205,416 | 11 | 64,736 |

Checks in `tests/test_pdb_corners.cpp`: counts sum to the table size, one state at depth 0, 18 at depth 1, 243 at depth 2, maximum depth 11, and sampled consistency (neighbours differ by at most 1, every non-solved state has a neighbour one step closer).

## 6-edge table builder (CPU reference)

`src/pdb/edge6_builder.hpp` uses the same generic BFS (`src/pdb/bfs_builder.hpp`), parameterised by three pure functions: `unrank`, `step`, `index`. Tracked pieces are UR UF UL UB DR DF. Built in about 130 s single-threaded.

| depth | states | depth | states |
|---|---|---|---|
| 0 | 1 | 6 | 2,508,618 |
| 1 | 18 | 7 | 13,189,082 |
| 2 | 230 | 8 | 23,497,569 |
| 3 | 2,747 | 9 | 3,039,786 |
| 4 | 30,847 | 10 | 239 |
| 5 | 308,783 | | |

Checks in `tests/test_pdb_edges.cpp` mirror the corner ones (counts sum to 42,577,920, one state at depth 0, 18 at depth 1, sampled consistency). These counts have not been compared against published figures yet; the internal checks are what vouch for them.

## Saving and loading tables

`tools/build_tables.cpp` builds both tables and saves them to `./tables/` (`corners.pdb`, `edge6.pdb`). About 6 minutes the first time; afterwards it finds the valid files and exits immediately.

```
g++ -std=c++17 -O2 -Isrc tools/build_tables.cpp -o build_tables
./build_tables                 # build missing tables, skip valid ones
./build_tables --verify        # check existing files only (histogram + structure), exit code 1 if bad
./build_tables --force         # rebuild and overwrite
./build_tables --out /path     # use another directory
```

File format (`src/pdb/table_io.hpp`): 24-byte little-endian header (magic `CGPU`, u32 version, u32 kind, u32 reserved, u64 entry count) followed by one byte per entry in index order. Sizes: corners 88,179,864 bytes, edge6 42,577,944 bytes. Loading validates magic, version, kind, entry count and exact file size, and writes go through a temporary file plus rename, so a crash cannot leave a half-written table. The `tables/` directory is generated output and should not be committed.

## GPU table builder (CUDA)

`src/pdb/gpu_builder.cuh` runs the same BFS on the GPU. The table lives in VRAM at 1 byte per entry. There is one kernel launch per depth `d`, and every thread owns one table entry: if the entry equals `d`, the thread unranks the state, applies the 18 moves, ranks each child, and writes `d+1` if the child is unvisited. Different threads may write `d+1` to the same entry in the same launch; that race is benign (identical values, and nobody reads `d+1` as frontier during that launch), so the table needs no atomics. Each launch counts its frontier with a warp ballot and one atomic per warp, and a count of 0 ends the BFS. The counts are the depth histogram.

A pattern is a traits struct (`CornerPattern`, `Edge6Pattern`) with three pure functions: `unrank`, `step`, `index`. Moves are passed from `__constant__` memory, because the host `constexpr` table `kMoves` is not visible on the device (hence the `apply_move*(Cube, Cube)` overloads).

`tools/gpu_build_tables.cu` builds both tables on the GPU, prints per-depth counts and timings, and compares every entry with the CPU reference files from `build_tables`. Exit code 0 only if both match exactly.

```
./build_tables                      # CPU reference files in ./tables (once, ~6 min)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/gpu_build_tables            # default architecture is sm_120 (RTX 5060 Ti)
```

Status: compiles for the device (clang CUDA front end to PTX, assembled with `ptxas`: 32 registers, no spills). Not yet run on a GPU. Known cost: each thread scans the full table once per depth (about 12 launches), which is fine for a one-off build and is the first thing to optimise if build time matters.

## Search building blocks (CPU reference)

**Canonical moves** (`src/cube/canonical.hpp`). The automaton state is the face of the previous move. Rule 1: never turn the same face twice in a row. Rule 2: opposite faces commute, so only the lower face id may come first (faces ordered `U R F D L B`, so `U D` is allowed and `D U` is not). `allowed_moves(last_face)` returns an 18-bit mask. Canonical sequence counts by length: 1, 18, 243, 3,240, 43,254, 577,368, 7,706,988; the growth factor is 13.35. Test: the set of states reachable within 5 moves is identical with and without pruning (621,649 states), so pruning never loses a state.

**Heuristic** (`src/search/heuristic.hpp`): `h = max(corner distance, 6-edge distance)`, taking a non-owning `PatternTables` view so the same function works on host and device pointers.

**CPU reference IDA\*** (`src/search/ida_cpu.hpp`): recursive, on full cubie states, with per-depth node counters. It defines the correct answers (solution length, node counts) that the GPU kernel must reproduce. Tested against true BFS distances (208 states at depths 1 to 5 are solved with exactly the right length) and random 10-move scrambles (valid solutions, never longer than the scramble, never shorter than h(root)).

```
./solve_cpu "R U2 F' D L B R2 U' F2 L' D2 B"     # scramble in standard notation
```

Example (12-move scramble): h(root) = 8; nodes per threshold 31, 415, 4,681, 60,475, 769,320 (growth about 12.7x per threshold); optimal solution found at 12 moves with 834,922 nodes in about 0.2 s, i.e. a CPU baseline of roughly 4 million nodes per second. Random positions need 17 to 18 moves, which is hours on this reference implementation; that gap is what the GPU kernel is for.

## GPU search

`src/search/gpu_solver.cuh`. Per IDA* iteration (threshold T):

1. **CPU frontier** (`frontier.hpp`): expand the tree breadth-first, with the same pruning as the search (canonical moves, cut when `g + max(h,1) > T`), until the layer holds at least `cpu_frontier_target` nodes (`--cpu-frontier`, default 20000, which gives a 43k-item layer). The GPU then grows it layer by layer (`expand_kernel`, same `expand_node` function as the CPU, so the same tree) until it holds at least `frontier_target` nodes (`--frontier`, default: 8 x the number of resident GPU threads, about 300k, which gives the 577k-item layer at depth 5). Layers are about 13x apart, so a layer is either too small to keep the GPU busy or expensive to build and copy on the CPU; expanding on the GPU avoids both. Item order after a GPU expansion is not deterministic (atomics), so the solution reported may differ between runs; its length and the node counts of every non-final iteration do not. `--cpu-frontier` larger than `--frontier` turns the GPU expansion off. The target is a minimum, so a hard cap `--max-frontier` (default 8M items, 56 bytes each) bounds the actual size: a layer is only expanded if the next one fits, otherwise the current layer is kept. If the tree is too small to reach the target (short scrambles), the CPU ends up doing most of the work and the GPU adds nothing; use harder positions to measure the GPU. Each node is a `WorkItem`: cubie state, packed move prefix (5 bits per move), depth, last face.
2. **Copy** the items to the GPU.
3. **Kernel**: a persistent grid (as many blocks as can be resident). Each thread repeatedly takes the next item with an atomic counter and runs `search_subtree` (`subtree.hpp`), an explicit-stack DFS. The first thread to reach the solved cube publishes the path with an `atomicCAS`; the others stop (polled every 16384 nodes and between items).
4. **Copy back** the solution flag, path and node counters.

`search_subtree` is a pure `__host__ __device__` function, so `tests/test_subtree_cpu.cpp` runs the identical code on the CPU and compares it with the recursive reference. It checks, for frontier sizes from 1 to 5 million: same solution, same number of iterations, and identical per-depth node counts in every iteration except the last. In the last iteration the search stops at the first solution; the frontier version has already entered all shallow nodes of its layers, so its counts can only be >= the reference there. (The same holds on the GPU, where the last iteration's counts also depend on thread timing.)

The heuristic is a compile-time policy (`HeuristicBoth`, `HeuristicCornersOnly`, `HeuristicEdgesOnly`): `solve_gpu<Policy>(...)`, selectable with `--heuristic`. Tables are plain 1 byte per entry in VRAM for now.

**Timing** is built in. Per iteration: CPU frontier time (host stopwatch), copy-in, kernel and copy-out (CUDA events), wall time, and kernel Mnodes/s; plus totals, end-to-end throughput, and the one-off table upload time.

```
./build/solve_gpu "R U2 F' D L B R2 U' F2 L' D2 B" --compare
./build/solve_gpu "R U2 F' D L B R2 U' F2 L' D2 B" --heuristic corners
./build/solve_gpu "..." --frontier 2000000 --max-frontier 4000000 --no-depth-stats    # totals-only counters
```

Status: the CUDA code compiles for the device (clang CUDA front end + `ptxas`, `sm_90`, with the clang vectorizer off because clang 18's NVPTX backend emits a `sub.s16x2` that `ptxas` rejects; nvcc is unaffected). Not yet run on a GPU. Measured by `ptxas`, no register spills; 48 to 64 registers and 1.1 to 1.4 KB of local memory (the explicit stack of `Cube` states) per thread. That per-thread stack is the first thing to shrink: with about 37k resident threads it adds up to roughly 50 MB, more than the L2.

## Multi-core frontier

The CPU frontier is built layer by layer. Large layers (4096+ items) are split into contiguous chunks, one per thread; each thread expands its chunk into its own vector and the chunks are concatenated in order, so the frontier (items, order, node counts) is identical for any thread count (`tests/test_subtree_cpu.cpp`, section 3). Use `solve_gpu ... --frontier-threads N` (default 0 = all hardware threads, 1 = serial). The last layer is memory-bound (about 56 bytes per item written), so expect less than linear scaling; measure with `--frontier-threads 1` against the default.

## Heuristic lab (CPU)

`./heuristic_lab [--scrambles N] [--length L] [--seed S]` compares heuristic variants by search nodes. Extra edge tables (`edge6_s0c`, `edge6_s1`, `edge6_s1c`) are built once and saved to `tables/`. Symmetry helpers are in `src/cube/symmetry.hpp` (`invert`, `mirror_central`), edge sets in `src/pdb/edge_set.hpp`. Findings on 13-move scrambles (nodes relative to corners + S0):

| variant | lookups | tables | fewer nodes |
|---|---|---|---|
| corners + S0 (current) | 2 | 2 | 1.00x |
| corners + S1 + S1c via symmetry | 3 | 2 | 1.85x |
| corners + S0 + S0c, two tables | 3 | 3 | 1.81x |
| corners + S0, plus inverse lookups | 4 | 2 | 1.68x |
| S1 symmetry + inverse lookups (all) | 6 | 2 | 2.63x |

S1 = {UR,UF,UL,UB,FR,FL} is mapped onto its complement by the central inversion, so one table answers for both halves. The corner table gains nothing from inverse lookups, because the corner pattern is the whole corner group and d(g) = d(g^-1). The lab is CPU only; GPU versions of these policies are not written yet.

## S1 + symmetry heuristic (`--heuristic s1sym`)

`HeuristicS1Sym` (`src/search/heuristic_s1.hpp`) is `max(corners, S1, S1 of the mirrored cube)`: 3 lookups, 2 tables. It needs `tables/edge6_s1.pdb`, which `heuristic_lab` builds once (about 3 minutes). The S1 index and the mirrored index are computed together in one pass over the 12 edge slots (packed 4-bit constants, so it runs on the GPU too). `tests/test_s1_heuristic.cpp` checks it against the lab reference on 100k random states. Works in `solve_cpu` and `solve_gpu`.

`HeuristicS1Inverse` (`--heuristic s1inv`) adds S1 and mirrored S1 on the inverse state: 5 lookups, 2 tables, about 2.8x fewer nodes than corners + S0 in the lab (against 1.9x for `s1sym`). The corner lookup on the inverse is left out because it never helps.

**Early-exit evaluation.** The search never needs the value of `h`, only whether `h > threshold - g` (the node is cut). Each policy therefore offers `exceeds(tables, cube, budget)`, which stops at the first lookup that already proves it (corners first, then S1, then the mirrored S1, then the inverse ones). Most nodes are cut, so most nodes pay for one or two lookups instead of all of them. The tree and the node counts are unchanged (`eval()` stays for the reference solver; the tests check `exceeds == (eval > budget)` for every policy and budget, and that the whole search gives the same counts as the reference). On the CPU this made a node 1.65x (`s1sym`) to 2.3x (`s1inv`) cheaper, against the old every-lookup evaluation; the GPU effect is not measured yet.

## Group-cooperative kernel (default; `--kernel thread` for the per-thread one)

Profiling the per-thread kernel (Nsight Compute, `s1sym`, 14-move iteration) showed: DRAM only 18% busy and L2 hit rate 94% (so table size is not the limit), but only 6.9 of 32 lanes active per warp, the load/store path 77% busy, and 1.3 KB of cube states per thread in local memory. Threads of one warp are simply in different states at any moment.

`src/search/warp_search.hpp` changes the unit of work: a group of 16 lanes searches ONE path together. At each node lane `j` applies the `j`-th allowed move and runs the cut test on that child (every lane does the same kind of work); the group votes which children survive and whether one is solved, then visits the survivors depth-first from one stack per group, kept in shared memory (about 1 KB per group instead of 1.3 KB per thread; the kernel's local stack drops from about 1.2 KB to 200 bytes per thread). A warp holds two independent groups.

- A node is entered exactly when it is a child of an expanded node, so every complete IDA* iteration has the same per-depth node counts as the reference. The final iteration may end earlier with a different, equally optimal solution (a solved child is noticed when its parent is expanded).
- All logic is plain `__host__ __device__` code. `emulate_group_search` runs the lanes one after another on the CPU; `tests/test_warp_search_cpu.cpp` checks it against the recursive reference for four heuristics and two frontier sizes. The GPU kernel (`ida_warp_kernel` in `gpu_solver.cuh`) only adds ballots, shared memory and `__syncwarp`.
- Register cap: `__launch_bounds__(128, CUBEGPU_WARP_MIN_BLOCKS)` caps registers per thread: 4 = 128, 5 = 96, 6 = 80, 8 = 64. With local-memory traffic removed (see below) the cap pays off: 15-move iteration 111.8 ms (4), 99.2 (5), **95.8 (6, default)**, 99.1 (7), 101.0 (8). Before that fix the 80-register cap was 1.7x slower because every spill and array went to local memory. Override with `-DCMAKE_CUDA_FLAGS=-DCUBEGPU_WARP_MIN_BLOCKS=n`. With the packed delta search (below) the sweep gave 68.4 ms (4), 58.8 (5), **52.9 (6)**, 53.2 (7).
- Limit: a node must have at most 16 moves, which holds for every node except the root, so items must have depth 1 or more; a depth-0 frontier falls back to the per-thread kernel.
- It is the default kernel (`--kernel thread` selects the per-thread one). Measured on an RTX 5060 Ti (`s1sym`, 16-move scramble): 1.7 to 1.9x faster than the per-thread kernel on every complete iteration (15-move iteration, 698M nodes: 392 ms against 204 ms; 3.4 Gnodes/s against 1.8), identical node counts, and `--compare` says MATCH on a 14-move scramble. Compare kernels on complete iterations only: the final iteration stops at the first solution, so its length varies from run to run.

## Last-level shortcut (both kernels)

A node with one move left has children with budget 0, and such a child survives only if it IS the solved cube. So those children are not built and evaluated: the parent is compared with the inverse of each allowed move (`parent * m == identity` iff `parent == inverse(m)`). The children are still counted, so node counts are unchanged. Switch off with `-DCUBEGPU_LAST_LEVEL_SHORTCUT=0`.

Measured effect: small (about 0 to 10%). The pattern databases prune so hard that almost no node survives to the last levels. Per-depth counts of one iteration (14-move scramble, s1sym, T = 14): 1, 18, 243, 3,240, 43,254, 577,152, 6.5M, 30.1M (budget 7), 14.9M, 1.2M, 40k, 885, 15 and 0 nodes at depths 0..14. The bulk of the work is in the middle of the tree (budgets 5 to 8), not at the end.

## Tail table (`--tail-depth K`, default 0 = off)

`src/search/tail_table.hpp` holds every cube within K <= 5 moves of the solved cube (1, 19, 262, 3,502, 46,741, 621,649 states for K = 0..5), each with its exact distance and the moves that solve it, in an open-addressing hash set with exact keys (a hit is never a false positive). It is built on the CPU by a breadth-first search in milliseconds and uploaded once.

A node with `budget <= K` moves left that passes the heuristic cut is looked up once: in the table with distance <= budget means the solution is the path so far plus the stored moves; not in it means no solution exists below it. Either way the node is not expanded, so the last K levels of every IDA* iteration are never searched. The probe runs only on nodes that reach budget K (and on work items whose budget is already <= K), not on every node.

Node counts therefore drop for real: complete iterations match the reference exactly down to depth `threshold - K` and are smaller below it (`--compare` checks exactly that). `--tail-depth 0` is the previous behaviour (with the last-level shortcut). `tests/test_tail_table.cpp` checks the sizes, the lookups, and both searches (per-thread and group) against the reference for K = 1..5. Measured on a full 15-move iteration (RTX 5060 Ti): 188.9 ms with K = 0, 188.3 (K=2), 199.9 (K=3), 187.6 (K=4), 189.5 (K=5), i.e. no gain, because (see above) there are almost no nodes in the last levels for the table to remove. It is kept as an option and for weaker heuristics.

## Child-delta tables (default for s1sym + warp kernel; `--no-delta` to turn off)

Measured on a 13-move iteration (T=13): 92.5% of all children are cut, 73.6% by the first (corner) lookup, and each of them still costs a move application and a random table read. The child-delta tables decide all children of a node from the PARENT's entries instead (`src/search/delta_tables.hpp`).

For a pattern state s the value of the state after move m is h(s) + d with d in {-1, 0, +1}. One u64 per table state holds h(s) (4 bits) and the 18 steps (2 bits each): 88,179,840 entries for the corners and 42,577,920 for S1, about 1 GB of VRAM in all, built on the GPU at start-up in a few seconds from the byte tables already loaded. For a node c the three reads are `corners[corner_index(c)]`, `S1[direct index of c]` and `S1[mirrored index of c]`; the child c*M is cut iff `h + step(M) > budget` for the corners or S1, or the mirrored entry at move `mirror_central_move(M)` (because mirror(c*M) = mirror(c)*mirror(M)). A child that is not cut is the solved cube iff c equals the inverse of M. Only survivors apply their move (when they are visited). The verdicts are identical to `HeuristicS1Sym::exceeds`, so node counts, iterations and solutions are unchanged (`--compare` still applies).

Per expanded node this replaces about 18 random byte reads and 13 move applications by 3 uniform 8-byte reads (the same address in all lanes of a group). It trades L2 hits for DRAM reads. Measured on the RTX 5060 Ti, 16-move scramble, same node counts: 15-move iteration 187.4 ms -> 137.4 ms (1.36x), 14-move 17.3 -> 12.3 ms (1.41x). It is on by default where it applies (`--heuristic s1sym`, warp kernel, `--tail-depth 0`); `--delta` makes an unsupported combination an error, `--no-delta` gives the previous path. `tests/test_delta_tables.cpp` (CPU, sparse tables filled with the GPU's builder functions) checks the entries against the byte tables for all 18 moves including the mirrored lookup, `child_exceeds == S1Sym::exceeds` for budgets 0..13, and the group search against the reference.

### Local-memory traffic (profile of the delta kernel, 15-move iteration)

Counted with Nsight Compute: local-memory sectors 4.77 G loads + 4.10 G stores against 0.13 G global loads, i.e. the L2 (89% busy) is loaded by local memory, not by the table lookups (DRAM only 4.6% busy). Cause: an array indexed with a run-time value lives in local memory. Two sources were in the hot path and are fixed: `compose` indexes its first argument dynamically, so `advance()` on the cursor's own cube forced that cube into local memory (it now applies the move to the stack's shared copy of the node); and `s1::edge_indices` filled two `u8 pos[6]` arrays with run-time indices (it now packs the positions into registers and ranks them with `rank_arrangement_packed`). Compare with `-Xptxas -v` (stack frame, spills) and the `smsp__inst_executed_op_local_*` / `l1tex__t_sectors_pipe_lsu_mem_local_op_*` metrics.

### Packed search state (`src/search/packed_cube.hpp`)

After the local-memory fix the profile (15-move iteration, 126 registers) showed a kernel that is limited by instruction issue, not memory: L2 3%, DRAM 5%, issue slots 60% busy, 27 G instructions. Counting PTX instructions per building block (clang, as a proxy) put almost all of them in cube-state handling: S1 edge indices ~430 (a loop over 12 slots, twice), applying a move ~250 (`compose`, 20 table-driven byte updates), corner index ~80, the solved test ~105, against ~70 for the child verdicts themselves.

The delta search only ever needs three indices of a node and has to apply a move, so its node is a `PackedCube`: 6 words. Corners are 8 bytes (`piece | twist << 4`), the six S1 edges are 6 bytes (`slot | flip << 4`, indexed by PIECE, so the placement rank needs no scatter), and the same six bytes for the central mirror image (the other six edges). Applying a move is two `prmt` byte permutes plus a branch-free twist add for the corners, and four 12-entry byte lookups (`lookup12`, two `prmt` and a mask) for the edges; the mirror image uses the table of the mirrored move. The three indices come from byte extraction, a multiply that gathers the flip bits and the twist digits, and the same Lehmer ranking as before. The solved test (`parent == inverse(move)`) is six word compares and runs only for a child whose corner value is already 0. PTX proxy: indices 81 + 136, move 90, solved test 32 (against 80 + 427, 247 and 105).

The kernel is now `ida_warp_kernel<Policy, kPerDepth, kDelta>`: the delta instance keeps PackedCube on the stack (24 bytes per level instead of 40) and the move constants in `__constant__`/shared `PackedMove`s; `GroupStack` and `Cursor` are templates on the state type. `tests/test_packed_cube.cpp` checks 1.3 M states: `packed_apply == pack(compose)` for all 18 moves, the three indices against `corner_index` / `s1::edge_indices`, and the solved test; `tests/test_delta_tables.cpp` runs the group search on packed states against the reference.

### Why `s1inv` does not combine with the delta search (measured, `tools/inverse_delta_check.cpp`)

`s1inv` has 1.44x fewer nodes than `s1sym` (T=12: 215,776 against 312,880; T=13: 2.83 M against 4.06 M), but the delta kernel's cost is per EXPANDED node (one parent read, one move, three indices), not per child. Two obstacles: (1) there is no delta table for the inverse side: the inverse of a child is `m^-1 * c^-1`, a left multiplication that relabels pieces, so the S1 pattern of the inverse is not determined by the pattern of `c^-1` and the move (62 of 105 repeated test pairs gave different child indices); (2) checking the inverse when a node is expanded cuts the tree equally but still pays the expansion for nodes that survive the three delta lookups: 293,737 against 303,894 expansions at T=13 (0.97x), each now more expensive (two more indices and two more random reads). So it is a net loss and is not used by the delta kernel; `--heuristic s1inv` (no delta tables) still exists.

## Hard cubes: ask, then fall back to a fast solver

An optimal search needs one iteration per move count, and each is about 11.7x longer than the one before (measured 12.0x and 11.8x). Cubes that need 17 or 18 moves take seconds to a minute, 19 moves tens of minutes, and a cube that needs 20 moves (e.g. the superflip) is projected at about 7 hours. So `solve_gpu` stops after the iteration with threshold 19 (`--ask-after N`, 0 = never) if it found nothing and asks:

```
No solution with at most 19 moves. Every cube can be solved in at most 20 moves, so this one needs exactly 20.
The next iteration (20 moves) is estimated at about 6.8 h on this GPU (the last one took 35 min, each iteration is ~11.7x longer);
it can finish earlier if a solution turns up before the whole tree is searched.
Continue the optimal search? [y/N]  (N: print a fast solution that is not optimal, in about a second)
```

The estimate is the measured wall time of the last iteration times 11.7. `y` continues the optimal search; anything else (or no input at all, e.g. a script) uses the fast solver; `--answer y|n` answers without asking.

The fast solver (`src/search/two_phase.hpp`, also standalone as `solve_fast "scramble" [--ms N]`, no tables needed) is Kociemba's two-phase algorithm. Let H = <U, D, R2, L2, F2, B2>. Phase 1 searches with all 18 moves for a sequence that puts the cube into H (every corner twist and edge flip 0, the four middle-slice edges back in the middle slice): its state is (twist 3^7, flip 2^11, slice position C(12,4) = 495), small enough for pruning tables made by breadth-first search over coordinate pairs (twist x slice, flip x slice). Phase 2 solves the cube inside H with the 10 moves of H: state (corner permutation 8!, permutation of the 8 non-slice edges 8!, slice permutation 4!), again with two pair tables. Both phases are IDA*. The first solution comes immediately; the solver then enumerates longer phase-1 solutions that leave a shorter phase 2 until a time budget (300 ms by default) is used. On 300 random cubes: average 20.5 moves (50 ms budget), longest 23, all verified. The superflip comes out at 21 to 22 moves although its optimum is 20. The solution is valid but not guaranteed shortest, and the program says so.

## Long runs

`solve_gpu` prints each IDA* iteration as soon as it finishes, so a run that takes hours shows its progress. If a run is interrupted after the row for threshold T has been printed, the iterations up to T found no solution, and `--start-threshold T+1` continues from there (do not combine it with `--compare`).

Measured on an RTX 5060 Ti (`s1sym`, warp kernel, about 3.4 to 3.6 Gnodes/s): a 17-move cube in 36.7 s (118 billion nodes; the 17-move iteration alone searched 118G, 13.1x the 16-move one), and three 18-move cubes in 35 to 49 s (the final 18-move iteration stopped after 0.02% to 3.4% of its full ~1.5 trillion nodes, so the time to the first solution varies a lot). A full iteration is about 20T nodes at 19 moves and about 270T at 20 moves (estimates from the 13x growth), which is hours to a day.

Known-length hard positions: any prefix of length k of an optimal sequence is itself at distance exactly k (a subpath of a shortest path is a shortest path). The superflip sequence `U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2` (20 moves, verified to produce the superflip with this repository's cube model, optimal length 20 according to the literature) therefore gives positions of exactly 17, 18 and 19 moves by cutting it after 17, 18 or 19 moves.

## Baselines to keep in mind

Numbers from the sources, on different hardware, not measured here:
- Korf 1997: corner table + two 6-edge tables (82 MB), about 700,000 nodes/s on a Sun Ultra 1; a full depth-18 search was estimated at under four weeks.
- ozimchuk/cuda-cube-solver (author's own benchmark, RTX 5060 Ti, unverified): median 0.020 s per random cube, 37.8 cubes/s in bulk, with a 7.8 GB coset table in VRAM (30 billion entries) and six lookups per node. CPU solvers it compares against (nxopt, vcube) take about 0.8 to 1 s per cube and need 21 to 23 GB of RAM.

## Build and test

```
cmake -S . -B build && cmake --build build && ctest --test-dir build --output-on-failure
```

or directly: `g++ -std=c++17 -O2 -Isrc tests/test_cube.cpp -o test_cube && ./test_cube`

## Known limitations / next steps

- `kMoves` is a host `constexpr` table; it must be mirrored into `__constant__` memory when device code is added.
- `popcount32` uses `__builtin_popcount` on the host (GCC/Clang).
- Next: table builder (BFS from solved, 1 byte/entry then packed to 4 bits), then the baseline search.
