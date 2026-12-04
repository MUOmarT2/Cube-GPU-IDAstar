<div align="center">

# CubeGPU

**Optimal Rubik's Cube solver on a single NVIDIA GPU**

Finds the *shortest* solution of any 3×3×3 scramble (half-turn metric, at most 20 moves)<br>
with a CUDA IDA\* search that visits about **12 billion positions per second** on a mid-range GPU.

![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-3.24%2B-064F8C?logo=cmake&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![Platform](https://img.shields.io/badge/platform-Linux-lightgrey?logo=linux&logoColor=white)

</div>

```text
$ ./build/solve_gpu "U' L2 U L F2 R' U' F' B U' L' R2 U' B L U2" --heuristic s1sym
...
solution (16 moves): ...
solution check: solves the cube
```

## Highlights

- **Optimal, not just short.** IDA\* with admissible pattern-database heuristics, so the answer is a shortest solution, verified by applying it to the scramble.
- **Fast.** About 12 G nodes/s sustained on an RTX 5060 Ti. A full 17-move iteration (1.25 × 10¹¹ nodes) takes about 10 s.
- **Small, fixed memory footprint.** Each node lives in 24 bytes of registers, with no local-memory stack. Three 8-byte table reads decide all 18 children of a node.
- **Runs on any recent NVIDIA GPU.** Launch sizes come from the device's SM count and occupancy at run time, and the build targets the GPU it is compiled on.
- **Never stuck.** Before a very long iteration (default: past 19 moves) it asks whether to keep searching or print a fast, near-optimal answer from a built-in two-phase solver.
- **Tested against a CPU reference.** The search code is plain `__host__ __device__` C++, so the same functions are checked on the CPU against a recursive IDA\* and exhaustive BFS.

## Performance

Measured on an RTX 5060 Ti (36 SMs) with `--heuristic s1sym`. Each IDA\* iteration searches every position up to the depth limit:

| depth limit | nodes visited | kernel time | throughput |
|---:|---:|---:|---:|
| 15 | 7.3 × 10⁸ | 62 ms | 11.8 G/s |
| 16 | 9.5 × 10⁹ | 0.78 s | 12.2 G/s |
| 17 | 1.25 × 10¹¹ | 10.2 s | 12.2 G/s |

Each extra move multiplies the work by about 13. Most random cubes need 17 or 18 moves, which takes seconds to a few minutes. The rare 20-move positions take hours.

## How it works

1. **Cube model.** Corners and edges are stored as position plus orientation (the *cubie* model). The 18 face turns are pure functions on that state.
2. **Pattern databases.** Three precomputed tables give a lower bound on the moves left:
   - all 8 corners (88 M entries);
   - 6 of the edges (43 M entries);
   - the other 6 edges, reusing the same edge table through the cube's central symmetry.

   The heuristic is the maximum of the three.
3. **Child-delta tables.** At start-up the GPU turns each table into 8-byte entries. Each entry holds the state's value plus a 2-bit delta for every one of its 18 children, so a node is expanded with three memory reads instead of 54.
4. **Frontier split.**
   - The CPU expands the tree to depth 4 (about 43 k nodes).
   - The GPU expands one more level (about 577 k nodes).
   - That gives several work items per resident thread.
5. **Warp-cooperative IDA\*.**
   - Groups of 16 threads take work items from a global counter.
   - Each group runs an explicit-stack depth-first search, one child per lane.
   - The first group to reach the solved cube publishes its path with an atomic compare-and-swap, and the other groups stop.
6. **Fallback.** A Kociemba two-phase solver (CPU, under a second) provides the answer if the optimal search is stopped.

Every step, with measurements, is written up in the [development log](docs/DEVLOG.md).

## Requirements

| | |
|---|---|
| OS | Linux (x86-64 or ARM64) |
| GPU | NVIDIA, compute capability **7.0 or newer** (Volta and later). Developed and measured on an RTX 5060 Ti |
| GPU memory | about **2 GB** free |
| Driver | one that supports your CUDA toolkit version (`nvidia-smi` shows the highest it supports) |
| Disk | about 260 MB for the lookup tables |
| Build tools | provided by the conda environment below, or a system CUDA toolkit, CMake 3.24+ and a C++17 compiler |

## Quick start

### 1. Get the code and the build environment

```bash
git clone https://github.com/MUOmarT2/Cube-GPU-IDAstar.git
cd Cube-GPU-IDAstar
conda env create -f environment.yml
conda activate cubegpu
```

The environment provides `nvcc`, CMake and a compatible host compiler, so the system needs only the NVIDIA driver. It pins CUDA 12.8, which RTX 50-series cards need. On an older driver, lower `cuda-version` in `environment.yml` before creating the environment.

### 2. Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

By default the CUDA code is compiled for the GPU in the machine you build on (`native`). To build somewhere else, or for several cards, set the architecture yourself:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86          # one card, e.g. RTX 30-series
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=all-major    # portable binary for every major architecture
```

Without `nvcc`, the CPU tools and tests still build, and the GPU targets are skipped.

### 3. Build the lookup tables (once)

```bash
./build/build_tables                  # corner + edge tables, about 6 minutes
./build/heuristic_lab --scrambles 1   # symmetric edge table used by the fast heuristic, a few minutes
```

The tables are written to `./tables/` and loaded from there. You can copy them between machines.

### 4. Solve

A scramble is the sequence of moves applied to a solved cube. Faces are `U R F D L B`. A plain letter is a clockwise quarter turn, `'` is counter-clockwise and `2` is a half turn.

```bash
./build/solve_gpu "R U2 F' D L B R2 U' F2 L' D2 B" --heuristic s1sym
```

The output has one row per IDA\* iteration (depth limit, nodes, time, throughput), then the optimal solution and a check that it solves the cube.

## Usage

### `solve_gpu`: optimal solver

| option | default | meaning |
|---|---|---|
| `--heuristic s1sym` | `both` | the fast heuristic (corners + both edge halves) with child-delta tables. **Recommended.** |
| `--ask-after N` | `19` | after the iteration at depth `N` finishes without a solution, ask whether to continue. `0` never asks. |
| `--answer y\|n` | none | answer that question in advance (for scripts). `n` prints the two-phase solution. |
| `--compare` | off | also run the CPU reference and check that the node counts match |
| `--tables DIR` | `tables` | where the lookup tables are |

Run `./build/solve_gpu --help` to list the tuning options: frontier sizes, kernel variant, start depth.

To use a different GPU on a multi-GPU machine, choose it with `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=1 ./build/solve_gpu "..." --heuristic s1sym
```

### Other tools

| tool | what it does |
|---|---|
| `solve_fast "<scramble>"` | two-phase solver on the CPU. Needs no GPU or tables. Typically 20 to 23 moves in well under a second. |
| `solve_cpu "<scramble>"` | single-threaded CPU IDA\*, the reference the GPU search is checked against |
| `gpu_build_tables` | rebuilds the tables on the GPU and compares them byte for byte with the CPU files |

## Tests

```bash
ctest --test-dir build --output-on-failure
```

Several tests need `./tables`. The table-builder tests take a few minutes each.

## Project layout

```text
src/cube/        cube model, moves, permutation ranking, symmetry, notation
src/pdb/         pattern-database builders (CPU and CUDA) and the on-disk table format
src/search/      IDA* (CPU reference and GPU), frontier, packed state, delta tables, two-phase solver
src/util/        timers and CUDA helpers
tools/           command-line programs (solvers, table builders)
tests/           unit and cross-check tests
naive_solution/  an early beginner-method solver (layer by layer), for comparison
docs/            development log
```

## References

- R. E. Korf, *Finding Optimal Solutions to Rubik's Cube Using Pattern Databases*, AAAI 1997.
- H. Kociemba, *The Two-Phase Algorithm*, kociemba.org.
- T. Rokicki, H. Kociemba, M. Davidson, J. Dethridge, *The Diameter of the Rubik's Cube Group Is Twenty*, SIAM J. Discrete Math., 2013.
- E. D. Demaine, S. Eisenstat, M. Rudoy, *Solving the Rubik's Cube Optimally is NP-complete*, STACS 2018.

## License

[MIT](LICENSE)
