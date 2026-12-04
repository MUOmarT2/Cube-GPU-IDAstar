// gpu_solver.cuh - GPU IDA*: CPU-built frontier + persistent-thread DFS kernel.
//
// Per IDA* iteration (threshold T):
//   1. CPU  : build_frontier() expands the tree breadth-first to a SMALL layer of work items
//             (options.cpu_frontier_target, ~20k items: cheap to build and copy).
//   2. copy : the items go to the GPU.
//   2b GPU  : expand_kernel grows that layer to options.frontier_target items, one layer per launch
//             (the same expand_node() the CPU uses). Layers are ~13x apart, so doing this on the GPU
//             avoids building and copying a layer of tens of MB on the CPU.
//   3. GPU  : a persistent grid (as many blocks as can be resident) runs ida_kernel. Each thread
//             repeatedly takes the next item with an atomic counter and runs search_subtree() (the
//             same __host__ __device__ function the CPU test checks) on it. The first thread to reach
//             the solved cube publishes the path with an atomicCAS; everyone else stops.
//   4. copy : solution flag, path and node counters come back.
// Every stage is timed (host stopwatch for the CPU stage, CUDA events for copies and the kernel).
//
// The heuristic is a policy (HeuristicBoth / HeuristicCornersOnly / HeuristicEdgesOnly):
// solve_gpu<Policy>(...). Tables are plain 1 byte per entry in VRAM for now (packing comes later).
//
// Defines kernels: include from ONE .cu file per executable (device_moves.cuh defines __constant__).
#pragma once

#include <algorithm>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

#include "cube/device_moves.cuh"
#include "search/frontier.hpp"
#include "search/limits.hpp"
#include "search/subtree.hpp"
#include "search/types.hpp"
#include "search/warp_search.hpp"
#include "util/cuda_buffer.cuh"
#include "util/cuda_check.cuh"
#include "util/timer.hpp"

namespace cubegpu {

struct GpuIteration;

struct GpuSolveOptions {
    u64 frontier_target = 0;      // minimum size of the layer the search kernel starts from; 0 = auto (8 x resident threads)
    u64 cpu_frontier_target = 20000;  // the CPU builds layers until this size; the GPU expands the rest
                                      // (0 or >= frontier_target: the CPU builds the whole frontier)
    u64 max_frontier_items = u64{8} << 20;  // hard cap on the frontier size (56 bytes per item)
    int frontier_threads = 0;     // CPU threads for building the frontier; 0 = all hardware threads
    bool warp_kernel = true;      // group-cooperative search kernel (warp_search.hpp); false = one DFS per thread
    bool per_depth_stats = true;  // kernel counts nodes per depth (small cost); false = totals only
    int max_depth = kMaxSolveDepth;
    int min_threshold = 0;        // first IDA* threshold to try (max'ed with h(root)); to resume a run, pass
                                  // the first threshold not yet completed (earlier ones found no solution)
    std::function<void(const GpuIteration&)> on_iteration;  // called as soon as each iteration is finished
    // Called after every iteration that found no solution. Return false to stop the search there (the
    // result then has found == false and stopped == true). Lets a caller ask the user before an
    // iteration that may take hours.
    std::function<bool(const GpuIteration&)> should_continue;
};

struct GpuIteration {
    int threshold = 0;
    int frontier_depth = 0;  // depth of the layer the search kernel started from
    u64 frontier_size = 0;
    u64 nodes_at_depth[kMaxSolveDepth + 1] = {};  // frontier part + kernel part (kernel part only if per_depth_stats)
    u64 nodes_frontier = 0;                       // entered while building the frontier (CPU and GPU expansion)
    u64 nodes_kernel = 0;                         // entered by the kernel (GPU)
    double frontier_ms = 0.0;                     // CPU: frontier generation
    double copy_in_ms = 0.0;                      // host -> device: work items
    double expand_ms = 0.0;                       // GPU: growing the frontier layer by layer
    double kernel_ms = 0.0;                       // GPU: search kernel
    double copy_out_ms = 0.0;                     // device -> host: result and counters
    double wall_ms = 0.0;                         // whole iteration, host stopwatch
    u64 nodes() const { return nodes_frontier + nodes_kernel; }
};

struct GpuSolveResult {
    bool found = false;
    bool stopped = false;  // should_continue returned false
    std::vector<int> moves;
    std::vector<GpuIteration> iterations;
    double total_ms = 0.0;  // whole solve, host stopwatch (excludes table upload)
    u64 total_nodes() const {
        u64 total = 0;
        for (const auto& it : iterations) total += it.nodes();
        return total;
    }
    u64 kernel_nodes() const {
        u64 total = 0;
        for (const auto& it : iterations) total += it.nodes_kernel;
        return total;
    }
    double kernel_ms() const {
        double total = 0.0;
        for (const auto& it : iterations) total += it.kernel_ms;
        return total;
    }
};

// Pattern tables (and the optional tail table) resident in VRAM.
struct DeviceTables {
    DeviceBuffer<u8> corners;
    DeviceBuffer<u8> edge6;
    DeviceBuffer<TailEntry> tail;
    DeviceBuffer<u64> delta_corners;  // child-delta tables (add_delta_tables), empty if not built
    DeviceBuffer<u64> delta_s1;
    u32 tail_mask = 0;
    int tail_depth = 0;
    double upload_ms = 0.0;
    PatternTables view() const {
        PatternTables t{corners.data(), edge6.data()};
        if (tail_depth > 0) {
            t.tail = tail.data();
            t.tail_mask = tail_mask;
            t.tail_depth = tail_depth;
        }
        if (delta_corners.size() > 0) {
            t.delta_corners = delta_corners.data();
            t.delta_s1 = delta_s1.data();
        }
        return t;
    }
};

// Uploads the tables and the move cubes (and the tail table if given with depth >= 1). Call once; the
// context is initialised first so the reported time is the copy, not driver start-up.
inline DeviceTables upload_tables(const std::vector<u8>& corners, const std::vector<u8>& edge6,
                                  const TailTable* tail = nullptr) {
    CUBEGPU_CUDA_CHECK(cudaFree(nullptr));  // force context creation
    const Timer timer;
    DeviceTables t;
    t.corners = DeviceBuffer<u8>(corners.size());
    t.edge6 = DeviceBuffer<u8>(edge6.size());
    t.corners.upload(corners.data(), corners.size());
    t.edge6.upload(edge6.data(), edge6.size());
    if (tail != nullptr && tail->depth > 0) {
        t.tail = DeviceBuffer<TailEntry>(tail->slots.size());
        t.tail.upload(tail->slots.data(), tail->slots.size());
        t.tail_mask = tail->mask;
        t.tail_depth = tail->depth;
    }
    CUBEGPU_CUDA_CHECK(cudaMemcpyToSymbol(gpu::c_moves, kMoves.m, sizeof(kMoves.m)));
    const PackedMoveTable packed = build_packed_moves(kMoves.m);
    CUBEGPU_CUDA_CHECK(cudaMemcpyToSymbol(gpu::c_packed_moves, packed.m, sizeof(packed.m)));
    CUBEGPU_CUDA_CHECK(cudaDeviceSynchronize());
    t.upload_ms = timer.millis();
    return t;
}

// ------------------------------------------------------------------------------------ device ---
namespace gpu {

constexpr int kSearchBlockSize = 128;

struct DeviceResult {
    int found;  // 0 = not yet, 1 = a solution was published
    SolutionPath path;
};

// Stop predicate: another thread has published a solution.
struct StopOnFlag {
    const int* flag;
    CUBEGPU_HD bool operator()() const {
#if defined(__CUDA_ARCH__)
        return *reinterpret_cast<const volatile int*>(flag) != 0;
#else
        return false;
#endif
    }
};

template <class Policy, bool kPerDepth>
__global__ void ida_kernel(PatternTables tables, const WorkItem* items, u32 count, int threshold,
                           u32* next_item, DeviceResult* result, unsigned long long* hist) {
    using Counter = std::conditional_t<kPerDepth, DepthCounter, TotalCounter>;
    Counter counter;
    const StopOnFlag stop{&result->found};
    SolutionPath path;

    while (*reinterpret_cast<volatile int*>(&result->found) == 0) {
        const u32 index = atomicAdd(next_item, 1u);
        if (index >= count) break;
        const WorkItem item = items[index];
        if (search_subtree<Policy>(tables, c_moves, item, threshold, counter, stop, path)) {
            if (atomicCAS(&result->found, 0, 1) == 0) result->path = path;
            break;
        }
    }

    // hist[kMaxSolveDepth + 1] = total nodes; hist[d] = nodes at depth d (per-depth mode only).
    atomicAdd(&hist[kMaxSolveDepth + 1], static_cast<unsigned long long>(counter.total));
    if constexpr (kPerDepth) {
        for (int d = 0; d <= kMaxSolveDepth; ++d)
            if (counter.per_depth[d] != 0)
                atomicAdd(&hist[d], static_cast<unsigned long long>(counter.per_depth[d]));
    }
}

// One layer of the frontier: every item of `in` (depth g) is entered, and the children of the
// surviving ones are appended to `out` (order is not deterministic; the set is). If `out` would
// exceed max_out, `*overflow` is set and the layer must be discarded. A solved node is published.
template <class Policy>
__global__ void expand_kernel(PatternTables tables, const WorkItem* in, u32 count, int threshold,
                              WorkItem* out, u32* out_count, u32 max_out, int* overflow,
                              DeviceResult* result) {
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        WorkItem kids[kNumMoves];
        int n = 0;
        const WorkItem item = in[i];
        const Expansion e = expand_node<Policy>(tables, c_moves, item, threshold, kids, n);
        if (e == Expansion::Solved) {
            if (atomicCAS(&result->found, 0, 1) == 0) result->path = path_of(item);
            continue;
        }
        if (n == 0) continue;
        const u32 base = atomicAdd(out_count, static_cast<u32>(n));
        if (base + static_cast<u32>(n) > max_out) {
            *overflow = 1;
            continue;
        }
        for (int k = 0; k < n; ++k) out[base + k] = kids[k];
    }
}

// Group-cooperative search (see warp_search.hpp): kGroupLanes lanes search ONE path together, with one
// stack per group in shared memory. Items must have depth >= 1 (at most kGroupLanes moves per node).
constexpr int kWarpBlockSize = 128;
constexpr int kGroupsPerBlock = kWarpBlockSize / kGroupLanes;
static_assert(kGroupLanes == 16 && 32 % kGroupLanes == 0, "a group must divide a warp");

// Blocks per SM the compiler must leave room for: caps registers per thread at 65536 / (128 * n)
// (n = 4: 128, 5: 96, 6: 80, 8: 64). Measured on the RTX 5060 Ti (15-move iteration, packed delta
// search): 4 -> 68.4 ms (111 regs, no spills), 5 -> 58.8 (96, 32 B spills), 6 -> 52.9 (80, 146 B),
// 7 -> 53.2 (72, 196 B). 6 is the default.
// Override with -DCUBEGPU_WARP_MIN_BLOCKS=n (for example via CMAKE_CUDA_FLAGS) and compare.
#ifndef CUBEGPU_WARP_MIN_BLOCKS
#define CUBEGPU_WARP_MIN_BLOCKS 6
#endif

// kDelta: the child-delta search (HeuristicS1Sym with tables.delta_*): nodes are PackedCube values and
// children are decided from the parent's delta entries. Otherwise nodes are Cubes and every lane
// evaluates its child with the policy.
template <class Policy, bool kPerDepth, bool kDelta>
__global__ void __launch_bounds__(kWarpBlockSize, CUBEGPU_WARP_MIN_BLOCKS)
ida_warp_kernel(PatternTables tables, const WorkItem* items, u32 count, int threshold,
                u32* next_item, DeviceResult* result, unsigned long long* hist) {
    using State = std::conditional_t<kDelta, PackedCube, Cube>;
    using MoveData = std::conditional_t<kDelta, PackedMove, Cube>;
    __shared__ MoveData s_moves[kNumMoves];
    __shared__ u8 s_lane_moves[kLaneFaces * kGroupLanes];
    __shared__ GroupStack<State> s_stack[kGroupsPerBlock];
    __shared__ unsigned long long s_count[kGroupsPerBlock][kMaxSolveDepth + 1];

    for (int i = threadIdx.x; i < kNumMoves; i += blockDim.x) {
        if constexpr (kDelta) s_moves[i] = c_packed_moves[i];
        else s_moves[i] = c_moves[i];
    }
    for (int i = threadIdx.x; i < kLaneFaces * kGroupLanes; i += blockDim.x)
        s_lane_moves[i] = lane_move_entry(i / kGroupLanes, i % kGroupLanes);
    for (int i = threadIdx.x; i < kGroupsPerBlock * (kMaxSolveDepth + 1); i += blockDim.x)
        (&s_count[0][0])[i] = 0;
    __syncthreads();

    const int group = threadIdx.x / kGroupLanes;
    const int lane = threadIdx.x % kGroupLanes;
    const unsigned base = (threadIdx.x & 31u) & ~(static_cast<unsigned>(kGroupLanes) - 1u);  // first lane of my group in the warp
    const unsigned gmask = ((1u << kGroupLanes) - 1u) << base;
    const bool leader = lane == 0;
    GroupStack<State>& st = s_stack[group];
    unsigned long long* cnt = s_count[group];
    const auto sync = [gmask] { __syncwarp(gmask); };
    const auto apply = [&](const State& state, int move) {
        if constexpr (kDelta) return packed_apply(state, s_moves[move]);
        else return apply_move(state, s_moves[move]);
    };
    const volatile int* found_flag = &result->found;
    u32 steps = 0;

    for (bool running = true; running;) {
        // ---- take the next work item (leader fetches, everyone learns it)
        u32 index = 0;
        int stop = 0;
        if (leader) {
            stop = *found_flag;
            if (!stop) index = atomicAdd(next_item, 1u);
        }
        index = __shfl_sync(gmask, index, base);
        stop = __shfl_sync(gmask, stop, base);
        if (stop != 0 || index >= count) break;

        const WorkItem item = items[index];
        const int g0 = item.g;
        if (leader) ++cnt[g0];
        const ItemVerdict entered = enter_item<Policy>(tables, item, threshold);
        if (entered.entry == ItemEntry::Solved) {
            if (leader && atomicCAS(&result->found, 0, 1) == 0) {
                result->path = path_of(item);
                append_tail(result->path, entered.tail);
            }
            break;
        }
        if (entered.entry == ItemEntry::Cut) continue;

        State root;
        if constexpr (kDelta) root = pack(item.state);
        else root = item.state;
        if (leader) {
            st.state[0] = root;
            st.face[0] = item.last_face;
        }
        sync();
        Cursor<State> cur{0, 0, static_cast<int>(item.last_face), root};

        // ---- depth-first search of this item, one node expansion per iteration
        for (;;) {
            LaneVerdict v{false, false, false, 0u};
            const u8 move = s_lane_moves[cur.face * kGroupLanes + lane];
            const int budget_child = threshold - (g0 + cur.level + 1);
            if constexpr (kDelta) {
                // three reads of the PARENT's entries (same address in every lane), no per-child table read
                const ParentEntries entries = parent_entries(tables, cur.state);
                if (move != kNoLaneMove)
                    v = lane_enter_child_delta(entries, cur.state, s_moves, move, budget_child);
            } else if (move != kNoLaneMove) {
                v = lane_enter_child<Policy>(tables, st.state[cur.level], s_moves, move, budget_child);  // shared copy: see advance()
            }
            const unsigned groupbits = (1u << kGroupLanes) - 1u;
            const u32 valid_mask = (__ballot_sync(gmask, v.valid) >> base) & groupbits;
            const u32 survive_mask = (__ballot_sync(gmask, v.survive) >> base) & groupbits;
            const u32 solved_mask = (__ballot_sync(gmask, v.solved) >> base) & groupbits;
            if (leader) cnt[g0 + cur.level + 1] += static_cast<unsigned>(__popc(valid_mask));

            if (solved_mask != 0) {
                const int solving = lowest_set_bit(solved_mask);
                const u32 tail = __shfl_sync(gmask, v.tail, base + solving);  // moves below the solving child
                if (leader && atomicCAS(&result->found, 0, 1) == 0) {
                    result->path = solution_path(item, st, cur.level,
                                                 s_lane_moves[cur.face * kGroupLanes + solving]);
                    append_tail(result->path, tail);
                }
                running = false;
                break;
            }
            cur.alive = survive_mask;
            if (!advance(st, cur, apply, s_lane_moves, leader, sync)) break;  // item exhausted

            if ((++steps & 255u) == 0) {  // now and then: has another group found the solution?
                int flag = 0;
                if (leader) flag = *found_flag;
                flag = __shfl_sync(gmask, flag, base);
                if (flag != 0) {
                    running = false;
                    break;
                }
            }
        }
    }

    // ---- publish this group's node counts
    if (leader) {
        unsigned long long total = 0;
        for (int d = 0; d <= kMaxSolveDepth; ++d) total += cnt[d];
        atomicAdd(&hist[kMaxSolveDepth + 1], total);
        if constexpr (kPerDepth) {
            for (int d = 0; d <= kMaxSolveDepth; ++d)
                if (cnt[d] != 0) atomicAdd(&hist[d], cnt[d]);
        }
    }
}


// Builds the child-delta tables (delta_tables.hpp) from the byte tables already in VRAM. One thread per
// table entry; each entry applies the 18 moves to the state it stands for. Returns the time in ms.
__global__ void build_delta_corners_kernel(const u8* table, u64* out, u32 count) {
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride)
        out[i] = corner_delta_entry(table, c_moves, i);
}
__global__ void build_delta_s1_kernel(const u8* table, u64* out, u32 count) {
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride)
        out[i] = s1_delta_entry(table, c_moves, i);
}

}  // namespace gpu

// -------------------------------------------------------------------------------------- host ---

// Adds the child-delta tables to `t` (needs t.corners and t.edge6 = the S1 table). About 1 GB of VRAM.
inline double add_delta_tables(DeviceTables& t) {
    const Timer timer;
    t.delta_corners = DeviceBuffer<u64>(kCornerTableSize);
    t.delta_s1 = DeviceBuffer<u64>(kEdge6TableSize);
    const unsigned blocks = 36 * 16, threads = 128;
    gpu::build_delta_corners_kernel<<<blocks, threads>>>(t.corners.data(), t.delta_corners.data(), kCornerTableSize);
    CUBEGPU_CUDA_CHECK(cudaGetLastError());
    gpu::build_delta_s1_kernel<<<blocks, threads>>>(t.edge6.data(), t.delta_s1.data(), kEdge6TableSize);
    CUBEGPU_CUDA_CHECK(cudaGetLastError());
    CUBEGPU_CUDA_CHECK(cudaDeviceSynchronize());
    return timer.millis();
}

namespace detail {

template <class Policy, bool kPerDepth>
u64 resident_threads(const cudaDeviceProp& prop) {
    int blocks_per_sm = 0;
    CUBEGPU_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, gpu::ida_kernel<Policy, kPerDepth>, gpu::kSearchBlockSize, 0));
    return static_cast<u64>(prop.multiProcessorCount) * blocks_per_sm * gpu::kSearchBlockSize;
}

// Blocks of the group-cooperative kernel that can be resident on the whole device.
template <class Policy, bool kPerDepth, bool kDelta>
u64 resident_warp_blocks(const cudaDeviceProp& prop) {
    int blocks_per_sm = 0;
    CUBEGPU_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, gpu::ida_warp_kernel<Policy, kPerDepth, kDelta>, gpu::kWarpBlockSize, 0));
    return static_cast<u64>(prop.multiProcessorCount) * blocks_per_sm;
}

// Device memory for the frontier layers (two buffers, swapped after every expansion step).
struct FrontierBuffers {
    DeviceBuffer<WorkItem> a, b;
    explicit FrontierBuffers(u64 capacity) : a(capacity), b(capacity) {}
};

// One iteration on the GPU, starting from the CPU frontier `cpu`: upload, grow the layer on the GPU
// up to `target` items (never more than `max_items`), then run the search kernel on it. Fills the
// GPU timings and node counts of `it` (it.nodes_frontier / nodes_at_depth already hold the CPU part);
// returns true and fills `path` if a solution was found.
template <class Policy, bool kPerDepth>
bool run_gpu_iteration(const PatternTables& device_tables, const Frontier& cpu, int threshold,
                       u64 target, u64 max_items, bool warp, const cudaDeviceProp& prop,
                       FrontierBuffers& buffers, GpuIteration& it, SolutionPath& path) {
    DeviceBuffer<u32> d_next(1), d_out_count(1);
    DeviceBuffer<int> d_overflow(1);
    DeviceBuffer<gpu::DeviceResult> d_result(1);
    DeviceBuffer<unsigned long long> d_hist(kMaxSolveDepth + 2);
    d_next.zero();
    d_result.zero();
    d_hist.zero();

    CudaEvent e_start, e_copied, e_expanded, e_done, e_back;
    e_start.record();
    buffers.a.upload(cpu.items.data(), cpu.items.size());
    e_copied.record();

    // ---- grow the layer on the GPU
    WorkItem* cur = buffers.a.data();
    WorkItem* other = buffers.b.data();
    u64 count = cpu.items.size();
    int g = cpu.depth;
    const u32 max_out = static_cast<u32>(std::min<u64>(max_items, u64{1} << 31));
    bool solved_while_expanding = false;
    while (count > 0 && count < target && g < threshold && g < kMaxSplitDepth) {  // an empty layer: nothing left to search
        d_out_count.zero();
        d_overflow.zero();
        constexpr int kExpandBlock = 256;
        const unsigned grid = static_cast<unsigned>(std::max<u64>(1, std::min<u64>((count + kExpandBlock - 1) / kExpandBlock, 1u << 20)));
        gpu::expand_kernel<Policy><<<grid, kExpandBlock>>>(device_tables, cur, static_cast<u32>(count),
                                                          threshold, other, d_out_count.data(), max_out,
                                                          d_overflow.data(), d_result.data());
        CUBEGPU_CUDA_CHECK(cudaGetLastError());
        u32 produced = 0;
        int overflow = 0;
        gpu::DeviceResult res{};
        d_out_count.download(&produced, 1);  // synchronous: the layer is complete after this
        d_overflow.download(&overflow, 1);
        d_result.download(&res, 1);

        it.nodes_at_depth[g] += count;  // every item of the layer was entered
        it.nodes_frontier += count;
        if (res.found != 0) {
            path = res.path;
            solved_while_expanding = true;
            break;
        }
        if (overflow != 0) {  // next layer would not fit: keep this one (undo its count)
            it.nodes_at_depth[g] -= count;
            it.nodes_frontier -= count;
            break;
        }
        std::swap(cur, other);
        count = produced;
        ++g;
    }
    it.frontier_depth = g;
    it.frontier_size = count;
    e_expanded.record();
    if (solved_while_expanding || count == 0) {
        e_expanded.synchronize();
        it.copy_in_ms = CudaEvent::elapsed_ms(e_start, e_copied);
        it.expand_ms = CudaEvent::elapsed_ms(e_copied, e_expanded);
        return solved_while_expanding;
    }

    // ---- search kernel on the final layer
    // The group kernel needs depth >= 1 items (a node must have at most kGroupLanes moves); a depth-0
    // frontier (trivial threshold) uses the per-thread kernel.
    if (warp && g >= 1) {
        const u64 blocks_needed = (count + gpu::kGroupsPerBlock - 1) / gpu::kGroupsPerBlock;
        const auto launch = [&](auto delta_tag) {
            constexpr bool kDelta = decltype(delta_tag)::value;
            const u64 resident_blocks = resident_warp_blocks<Policy, kPerDepth, kDelta>(prop);
            const unsigned grid = static_cast<unsigned>(std::max<u64>(1, std::min(blocks_needed, resident_blocks)));
            gpu::ida_warp_kernel<Policy, kPerDepth, kDelta><<<grid, gpu::kWarpBlockSize>>>(
                device_tables, cur, static_cast<u32>(count), threshold, d_next.data(), d_result.data(),
                d_hist.data());
        };
        if (device_tables.delta_corners != nullptr) launch(std::true_type{});  // child-delta tables present
        else launch(std::false_type{});
    } else {
        const u64 blocks_needed = (count + gpu::kSearchBlockSize - 1) / gpu::kSearchBlockSize;
        const u64 resident_blocks = resident_threads<Policy, kPerDepth>(prop) / gpu::kSearchBlockSize;
        const unsigned grid = static_cast<unsigned>(std::max<u64>(1, std::min(blocks_needed, resident_blocks)));
        gpu::ida_kernel<Policy, kPerDepth><<<grid, gpu::kSearchBlockSize>>>(
            device_tables, cur, static_cast<u32>(count), threshold, d_next.data(), d_result.data(),
            d_hist.data());
    }
    CUBEGPU_CUDA_CHECK(cudaGetLastError());
    e_done.record();

    gpu::DeviceResult result{};
    std::vector<unsigned long long> hist(kMaxSolveDepth + 2);
    d_result.download(&result, 1);
    d_hist.download(hist.data(), hist.size());
    e_back.record();
    e_back.synchronize();

    it.copy_in_ms = CudaEvent::elapsed_ms(e_start, e_copied);
    it.expand_ms = CudaEvent::elapsed_ms(e_copied, e_expanded);
    it.kernel_ms = CudaEvent::elapsed_ms(e_expanded, e_done);
    it.copy_out_ms = CudaEvent::elapsed_ms(e_done, e_back);
    it.nodes_kernel = hist[kMaxSolveDepth + 1];
    if constexpr (kPerDepth)
        for (int d = 0; d <= kMaxSolveDepth; ++d) it.nodes_at_depth[d] += hist[d];

    if (result.found == 0) return false;
    path = result.path;
    return true;
}

}  // namespace detail

// Finds an optimal solution of `root` on the GPU, or found == false if the cube is invalid or no
// solution exists within options.max_depth. host_tables is used for the CPU frontier and the first
// threshold; device_tables (same contents, in VRAM) for the kernel.
template <class Policy = HeuristicBoth>
GpuSolveResult solve_gpu(const PatternTables& host_tables, const DeviceTables& device_tables,
                         const Cube& root, const GpuSolveOptions& options = {}) {
    GpuSolveResult result;
    if (!is_valid(root)) return result;
    const Timer total_timer;

    int device = 0;
    CUBEGPU_CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUBEGPU_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    const PatternTables dev = device_tables.view();

    const u64 resident = options.per_depth_stats ? detail::resident_threads<Policy, true>(prop)
                                                 : detail::resident_threads<Policy, false>(prop);
    const u64 max_items = std::max(options.max_frontier_items, u64{1});
    const u64 target = options.frontier_target != 0 ? options.frontier_target
                                                    : std::min<u64>(8 * resident, max_items);
    // The CPU builds layers only up to cpu_target; the GPU grows the layer from there.
    const u64 cpu_target = (options.cpu_frontier_target != 0 && options.cpu_frontier_target < target)
                               ? options.cpu_frontier_target
                               : target;
    detail::FrontierBuffers buffers(max_items);

    for (int threshold = std::max<int>(Policy::eval(host_tables, root), options.min_threshold);
         threshold <= options.max_depth; ++threshold) {
        GpuIteration it;
        it.threshold = threshold;
        const Timer iteration_timer;

        const Timer frontier_timer;
        const Frontier frontier = build_frontier<Policy>(host_tables, root, threshold, cpu_target,
                                                         max_items, options.frontier_threads);
        it.frontier_ms = frontier_timer.millis();
        it.frontier_depth = frontier.depth;
        it.frontier_size = frontier.items.size();
        it.nodes_frontier = frontier.nodes();
        for (int d = 0; d <= kMaxSolveDepth; ++d) it.nodes_at_depth[d] = frontier.nodes_at_depth[d];

        SolutionPath path{};
        bool found = frontier.found;
        if (found) path = frontier.solution;
        if (!found && !frontier.items.empty()) {
            found = options.per_depth_stats
                        ? detail::run_gpu_iteration<Policy, true>(dev, frontier, threshold, target, max_items, options.warp_kernel, prop, buffers, it, path)
                        : detail::run_gpu_iteration<Policy, false>(dev, frontier, threshold, target, max_items, options.warp_kernel, prop, buffers, it, path);
        }
        it.wall_ms = iteration_timer.millis();
        result.iterations.push_back(it);
        if (options.on_iteration) options.on_iteration(it);

        if (found) {
            result.found = true;
            result.moves.assign(path.moves, path.moves + path.length);
            break;
        }
        if (options.should_continue && !options.should_continue(it)) {
            result.stopped = true;
            break;
        }
    }
    result.total_ms = total_timer.millis();
    return result;
}

}  // namespace cubegpu
