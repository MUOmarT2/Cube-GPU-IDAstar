// test_pdb_edges.cpp - builds the 6-edge table on the CPU and checks its properties.
#include <chrono>
#include <cstdio>

#include "check.hpp"
#include "pdb/edge6_builder.hpp"

using namespace cubegpu;

int main() {
    const auto start = std::chrono::steady_clock::now();
    const std::vector<u8> table = build_edge6_table();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("built %zu entries in %.1f s\n", table.size(), seconds);

    const std::vector<u64> histogram = depth_histogram(table);
    u64 total = 0;
    for (size_t d = 0; d < histogram.size(); ++d) {
        std::printf("  depth %2zu : %llu\n", d, static_cast<unsigned long long>(histogram[d]));
        total += histogram[d];
    }

    CHECK(table.size() == kEdge6TableSize);
    CHECK(total == kEdge6TableSize);                      // every entry was reached
    CHECK(table[edge6_index(identity())] == 0);           // solved state
    CHECK(histogram[0] == 1);                             // and only that one
    CHECK(histogram[1] == 18);                            // each of the 18 moves changes the pattern

    // Consistency: neighbouring states differ by at most 1, and every state except the solved
    // one has a neighbour one step closer (sampled with a prime stride).
    bool ok = true;
    for (u64 i = 0; i < kEdge6TableSize; i += 4909) {
        const u32 index = static_cast<u32>(i);
        const Cube state = unrank_edges6(index);
        bool has_closer = (table[index] == 0);
        for (int move = 0; move < kNumMoves; ++move) {
            const int child = table[edge6_index(apply_move_edges(state, move))];
            const int diff = child - static_cast<int>(table[index]);
            if (diff < -1 || diff > 1) ok = false;
            if (diff == -1) has_closer = true;
        }
        if (!has_closer) ok = false;
    }
    CHECK(ok);

    return report();
}
