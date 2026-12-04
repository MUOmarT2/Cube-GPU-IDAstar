// test_pdb_corners.cpp - builds the corner table on the CPU and checks its properties.
#include <chrono>
#include <cstdio>

#include "check.hpp"
#include "pdb/corner_builder.hpp"

using namespace cubegpu;

int main() {
    const auto start = std::chrono::steady_clock::now();
    const std::vector<u8> table = build_corner_table();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("built %zu entries in %.1f s\n", table.size(), seconds);

    const std::vector<u64> histogram = depth_histogram(table);
    u64 total = 0;
    for (size_t d = 0; d < histogram.size(); ++d) {
        std::printf("  depth %2zu : %llu\n", d, static_cast<unsigned long long>(histogram[d]));
        total += histogram[d];
    }

    // Structure of the table.
    CHECK(table.size() == kCornerTableSize);
    CHECK(total == kCornerTableSize);                       // every entry was reached
    CHECK(table[corner_index(identity())] == 0);            // solved state
    CHECK(histogram[0] == 1);                               // and only that one

    // Small depths follow from the move set itself: 18 first moves, 18*17 minus commuting
    // duplicates = 243 distinct states after two moves.
    CHECK(histogram[1] == 18);
    CHECK(histogram[2] == 243);

    // Corner-only God's number in HTM.
    CHECK(histogram.size() == 12);                          // depths 0..11

    // Consistency: neighbouring states differ by at most 1, and every state except the solved
    // one has a neighbour one step closer (sampled with a prime stride).
    bool ok = true;
    for (u64 i = 0; i < kCornerTableSize; i += 4909) {
        const u32 index = static_cast<u32>(i);
        const Cube state = unrank_corners(index);
        bool has_closer = (table[index] == 0);
        for (int move = 0; move < kNumMoves; ++move) {
            const int child = table[corner_index(apply_move_corners(state, move))];
            const int diff = child - static_cast<int>(table[index]);
            if (diff < -1 || diff > 1) ok = false;
            if (diff == -1) has_closer = true;
        }
        if (!has_closer) ok = false;
    }
    CHECK(ok);

    return report();
}
