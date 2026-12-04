// limits.hpp - search limits shared by the CPU and GPU searches.
#pragma once

namespace cubegpu {

constexpr int kMaxSolveDepth = 20;  // God's number in the half-turn metric
constexpr int kMaxSplitDepth = 12;  // frontier nodes store their path at 5 bits per move in a u64

}  // namespace cubegpu
