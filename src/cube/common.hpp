// common.hpp - shared typedefs and host/device portability macros.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define CUBEGPU_HD __host__ __device__
#define CUBEGPU_UNROLL _Pragma("unroll")  // loop with constant bounds: keep its data in registers
#else
#define CUBEGPU_HD
#define CUBEGPU_UNROLL  // host compilers: nothing (g++ warns about an unknown pragma)
#endif

namespace cubegpu {

using u8  = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// Number of set bits. Hardware instruction on both host and device.
CUBEGPU_HD inline u32 popcount32(u32 x) {
#if defined(__CUDA_ARCH__)
    return static_cast<u32>(__popc(x));
#else
    return static_cast<u32>(__builtin_popcount(x));  // GCC / Clang
#endif
}

// Index of the lowest set bit. x must be non-zero.
CUBEGPU_HD inline u32 ctz32(u32 x) {
#if defined(__CUDA_ARCH__)
    return static_cast<u32>(__ffs(static_cast<int>(x)) - 1);
#else
    return static_cast<u32>(__builtin_ctz(x));
#endif
}

// Index (0..31) of the lowest set bit of x; x must be non-zero.
CUBEGPU_HD inline int lowest_set_bit(u32 x) {
#if defined(__CUDA_ARCH__)
    return __ffs(static_cast<int>(x)) - 1;
#else
    return __builtin_ctz(x);
#endif
}

}  // namespace cubegpu
