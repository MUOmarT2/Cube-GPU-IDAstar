// gpu_builder.cuh - CUDA breadth-first builder for pattern databases.
//
// Same algorithm as the CPU reference (bfs_builder.hpp), organised for the GPU:
//
//   * The table lives in VRAM, 1 byte per entry, initialised to kUnvisited; the solved state is 0.
//   * One kernel launch per BFS depth d. Every thread owns one table entry. If its entry equals d,
//     it unranks the state, applies the 18 moves, ranks each child and, if the child is still
//     unvisited, writes d+1.
//   * Different threads may write d+1 to the same entry in the same launch. That race is benign:
//     they all write the same value, and no thread in this launch ever reads d+1 as "frontier".
//     So no atomics are needed on the table.
//   * Each launch also counts its frontier (entries equal to d). A count of 0 ends the BFS, and the
//     counts are exactly the depth histogram.
//
// A "pattern" is a traits struct with three pure __host__ __device__ functions:
//     static Cube unrank(u32 index);
//     static Cube step(const Cube& state, const Cube& move_cube);
//     static u32  index(const Cube& state);
// Moves live in __constant__ memory (c_moves), because the host constexpr table is not visible on
// the device.
//
// This header defines a __constant__ variable and kernels: include it from ONE .cu file.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "cube/device_moves.cuh"
#include "cube/ranking.hpp"
#include "pdb/bfs_builder.hpp"  // kUnvisited, depth_histogram
#include "util/cuda_check.cuh"

namespace cubegpu {

// ------------------------------------------------------------------ patterns ---

struct CornerPattern {
    static constexpr u32 kSize = kCornerTableSize;
    CUBEGPU_HD static Cube unrank(u32 index) { return unrank_corners(index); }
    CUBEGPU_HD static Cube step(const Cube& s, const Cube& m) { return apply_move_corners(s, m); }
    CUBEGPU_HD static u32 index(const Cube& s) { return corner_index(s); }
};

struct Edge6Pattern {
    static constexpr u32 kSize = kEdge6TableSize;
    CUBEGPU_HD static Cube unrank(u32 index) { return unrank_edges6(index); }
    CUBEGPU_HD static Cube step(const Cube& s, const Cube& m) { return apply_move_edges(s, m); }
    CUBEGPU_HD static u32 index(const Cube& s) { return edge6_index(s); }
};

// -------------------------------------------------------------------- device ---

namespace gpu {

constexpr int kBlockSize = 256;  // multiple of 32 (the kernel uses full-warp ballots)

template <class P>
__global__ void expand_level_kernel(u8* table, u32 size, u8 depth, u32* frontier_count) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool in_frontier = (idx < size) && (table[idx] == depth);

    if (in_frontier) {
        const Cube state = P::unrank(idx);
        for (int move = 0; move < kNumMoves; ++move) {
            const u32 child = P::index(P::step(state, c_moves[move]));
            if (table[child] == kUnvisited) table[child] = static_cast<u8>(depth + 1);
        }
    }

    // Count the frontier: one warp ballot, then one atomic per warp.
    const unsigned ballot = __ballot_sync(0xffffffffu, in_frontier);
    if ((threadIdx.x & 31) == 0 && ballot != 0) atomicAdd(frontier_count, __popc(ballot));
}

}  // namespace gpu

// ---------------------------------------------------------------------- host ---

struct GpuBuildResult {
    std::vector<u8> table;          // table[index] = distance
    std::vector<u64> histogram;     // histogram[d] = number of entries at depth d
    double kernel_ms = 0.0;         // total GPU time of all BFS levels
};

// Builds the table for pattern P on the current CUDA device.
template <class P>
GpuBuildResult build_pattern_table_gpu() {
    constexpr u32 size = P::kSize;

    CUBEGPU_CUDA_CHECK(cudaMemcpyToSymbol(gpu::c_moves, kMoves.m, sizeof(kMoves.m)));

    u8* d_table = nullptr;
    u32* d_count = nullptr;
    CUBEGPU_CUDA_CHECK(cudaMalloc(&d_table, size));
    CUBEGPU_CUDA_CHECK(cudaMalloc(&d_count, sizeof(u32)));
    CUBEGPU_CUDA_CHECK(cudaMemset(d_table, kUnvisited, size));
    CUBEGPU_CUDA_CHECK(cudaMemset(d_table + P::index(identity()), 0, 1));  // solved state = depth 0

    cudaEvent_t start, stop;
    CUBEGPU_CUDA_CHECK(cudaEventCreate(&start));
    CUBEGPU_CUDA_CHECK(cudaEventCreate(&stop));
    CUBEGPU_CUDA_CHECK(cudaEventRecord(start));

    GpuBuildResult result;
    const u32 blocks = (size + gpu::kBlockSize - 1) / gpu::kBlockSize;
    for (int depth = 0; depth < kUnvisited; ++depth) {
        CUBEGPU_CUDA_CHECK(cudaMemset(d_count, 0, sizeof(u32)));
        gpu::expand_level_kernel<P><<<blocks, gpu::kBlockSize>>>(d_table, size,
                                                                static_cast<u8>(depth), d_count);
        CUBEGPU_CUDA_CHECK(cudaGetLastError());
        u32 frontier = 0;
        CUBEGPU_CUDA_CHECK(cudaMemcpy(&frontier, d_count, sizeof(u32), cudaMemcpyDeviceToHost));
        if (frontier == 0) break;  // nothing at this depth: BFS is complete
        result.histogram.push_back(frontier);
    }

    CUBEGPU_CUDA_CHECK(cudaEventRecord(stop));
    CUBEGPU_CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUBEGPU_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    result.kernel_ms = ms;

    result.table.resize(size);
    CUBEGPU_CUDA_CHECK(cudaMemcpy(result.table.data(), d_table, size, cudaMemcpyDeviceToHost));

    CUBEGPU_CUDA_CHECK(cudaEventDestroy(start));
    CUBEGPU_CUDA_CHECK(cudaEventDestroy(stop));
    CUBEGPU_CUDA_CHECK(cudaFree(d_table));
    CUBEGPU_CUDA_CHECK(cudaFree(d_count));
    return result;
}

}  // namespace cubegpu
