// device_moves.cuh - the 18 move cubes in __constant__ memory.
//
// The host constexpr table kMoves is not visible to device code, so kernels read the moves from here
// (filled once with cudaMemcpyToSymbol(gpu::c_moves, kMoves.m, sizeof(kMoves.m))), and c_packed_moves from
// build_packed_moves(kMoves.m).
// Defines a __constant__ variable: include from ONE .cu file per executable.
#pragma once

#include <cuda_runtime.h>

#include "cube/cube.hpp"
#include "search/packed_cube.hpp"

namespace cubegpu {
namespace gpu {

__constant__ Cube c_moves[kNumMoves];
__constant__ PackedMove c_packed_moves[kNumMoves];  // the same moves for the packed (child-delta) search

}  // namespace gpu
}  // namespace cubegpu
