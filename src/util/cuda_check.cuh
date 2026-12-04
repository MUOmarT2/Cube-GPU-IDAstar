// cuda_check.cuh - error checking for CUDA runtime calls.
#pragma once

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#define CUBEGPU_CUDA_CHECK(call)                                                          \
    do {                                                                                  \
        const cudaError_t cubegpu_err = (call);                                           \
        if (cubegpu_err != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(cubegpu_err), #call);                         \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)
