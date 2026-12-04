// test_canonical.cpp - checks the canonical-move automaton.
//
// 1. The mask-based automaton agrees with a direct pairwise statement of the two rules.
// 2. Completeness: the set of cube states reachable with canonical sequences of length <= N equals
//    the set reachable with ALL sequences of length <= N (so pruning never loses a state).
// 3. It actually prunes: the growth factor is close to the expected ~13.35.
#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

#include "check.hpp"
#include "cube/canonical.hpp"
#include "cube/notation.hpp"

using namespace cubegpu;

namespace {

// Direct statement of the rules for a pair of consecutive moves (independent of the masks).
bool pair_allowed(int prev, int next) {
    const int a = face_of(prev), b = face_of(next);
    if (a == b) return false;                       // same face twice
    if (b == (a + 3) % 6 && a > b) return false;    // opposite faces: only lower-id first
    return true;
}

std::string key_of(const Cube& c) {
    return std::string(reinterpret_cast<const char*>(&c), sizeof(Cube));
}

u64 count_by_mask(int last_face, int depth) {
    if (depth == 0) return 1;
    u64 total = 0;
    const u32 mask = allowed_moves(last_face);
    for (int m = 0; m < kNumMoves; ++m)
        if (mask & (1u << m)) total += count_by_mask(next_face(m), depth - 1);
    return total;
}

u64 count_by_pairs(int prev_move, int depth) {
    if (depth == 0) return 1;
    u64 total = 0;
    for (int m = 0; m < kNumMoves; ++m)
        if (prev_move < 0 || pair_allowed(prev_move, m)) total += count_by_pairs(m, depth - 1);
    return total;
}

void collect_canonical(const Cube& c, int last_face, int depth, std::unordered_set<std::string>& out) {
    out.insert(key_of(c));
    if (depth == 0) return;
    const u32 mask = allowed_moves(last_face);
    for (int m = 0; m < kNumMoves; ++m)
        if (mask & (1u << m)) collect_canonical(apply_move(c, m), next_face(m), depth - 1, out);
}

}  // namespace

int main() {
    // 1. Mask automaton == pairwise rules, for sequence counts up to length 6.
    std::vector<u64> counts;
    for (int depth = 0; depth <= 6; ++depth) {
        const u64 by_mask = count_by_mask(kNoFace, depth);
        CHECK(by_mask == count_by_pairs(-1, depth));
        counts.push_back(by_mask);
        std::printf("  canonical sequences of length %d: %llu\n", depth,
                    static_cast<unsigned long long>(by_mask));
    }
    CHECK(counts[1] == 18);
    CHECK(counts[2] == 243);  // matches the 243 distinct cube states at depth 2

    // 2. Completeness against an unpruned BFS to depth 5.
    constexpr int kDepth = 5;
    std::unordered_set<std::string> bfs_seen{key_of(identity())};
    std::vector<Cube> layer{identity()};
    for (int d = 1; d <= kDepth; ++d) {
        std::vector<Cube> next;
        for (const Cube& c : layer)
            for (int m = 0; m < kNumMoves; ++m) {
                const Cube child = apply_move(c, m);
                if (bfs_seen.insert(key_of(child)).second) next.push_back(child);
            }
        layer.swap(next);
        std::printf("  distinct cube states at depth %d: %zu\n", d, layer.size());
    }
    std::unordered_set<std::string> canonical_seen;
    collect_canonical(identity(), kNoFace, kDepth, canonical_seen);
    CHECK(canonical_seen == bfs_seen);
    std::printf("  states reachable within %d moves: %zu (canonical) vs %zu (all)\n", kDepth,
                canonical_seen.size(), bfs_seen.size());

    // 3. Growth factor between the last two lengths should be near 13.35.
    const double growth = static_cast<double>(counts[6]) / static_cast<double>(counts[5]);
    std::printf("  growth factor length 5 -> 6: %.3f\n", growth);
    CHECK(growth > 13.0 && growth < 13.7);

    // Notation round trip.
    const auto parsed = parse_moves("R U2 F' D L B'");
    CHECK(parsed.has_value() && moves_to_string(*parsed) == "R U2 F' D L B'");
    CHECK(!parse_moves("R X").has_value());
    CHECK(!parse_moves("R3").has_value());

    return report();
}
