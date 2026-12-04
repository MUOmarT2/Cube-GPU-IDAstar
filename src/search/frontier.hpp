// frontier.hpp - host-side frontier generation for the GPU search.
//
// Expands the search tree breadth-first from the root, layer by layer, with the same pruning rules
// as the search itself (canonical moves, cut when g + max(h,1) > threshold), until the layer holds
// at least `target_items` nodes or the threshold depth is reached. `max_items` is a hard cap on the
// frontier size: a layer is only expanded if the next one stays within it, otherwise the current
// layer is kept (a layer can be up to ~13x larger than the one before, so without the cap a target
// just above a layer size could produce a frontier of gigabytes). The nodes of the last layer are
// the GPU's work items; they have NOT been entered yet (the GPU counts and evaluates them), while
// every node above them was entered here and is counted in nodes_at_depth.
//
// Layer order equals depth-first pre-order restricted to that depth, so processing the items in
// order reproduces the recursive reference exactly.
//
// Multi-core: a large layer is split into contiguous chunks, one per thread; each thread expands its
// chunk into its own vector and the vectors are concatenated in chunk order. The result (items, order,
// node counts) is identical to the single-threaded build for any thread count. The only difference is
// the rare case where the solved cube turns up during expansion: counts then include the other
// chunks' work, and the solution reported is the first in layer order.
#pragma once

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include "cube/canonical.hpp"
#include "search/heuristic.hpp"
#include "search/types.hpp"

namespace cubegpu {

struct Frontier {
    std::vector<WorkItem> items;                  // nodes at `depth`, still to be entered
    int depth = 0;
    u64 nodes_at_depth[kMaxSolveDepth + 1] = {};  // nodes entered while expanding (depth < `depth`)
    bool found = false;                           // the solved cube turned up during expansion
    SolutionPath solution{};                      // valid iff found
    u64 nodes() const {
        u64 total = 0;
        for (u64 n : nodes_at_depth) total += n;
        return total;
    }
};

constexpr size_t kParallelMinItems = 4096;      // smaller layers are expanded on one thread
constexpr size_t kMinItemsPerThread = 1024;     // never give a thread fewer items than this
constexpr u64 kFlushEvery = 4096;               // produced-item counter is updated in batches

// What happens to a node at depth g when it is entered (shared by the CPU frontier and the GPU
// expansion kernel, so both build exactly the same tree).
enum class Expansion { Solved, Pruned, Expanded };

// Enters `item`: evaluates the heuristic; a solved node ends the search, a node with
// g + max(h,1) > threshold is cut, otherwise its children (canonical moves, in move-id order) are
// written to children[0, count).
template <class Policy>
CUBEGPU_HD Expansion expand_node(const PatternTables& tables, const Cube* move_cubes,
                                 const WorkItem& item, int threshold, WorkItem* children,
                                 int& count) {
    count = 0;
    const int g = item.g;
    const int budget = threshold - g;  // see search_subtree: "h > budget" via exceeds()
    if (Policy::exceeds(tables, item.state, budget)) return Expansion::Pruned;
    if (equal(item.state, identity())) return Expansion::Solved;
    if (budget < 1) return Expansion::Pruned;
    const u32 mask = allowed_moves(item.last_face);
    for (int move = 0; move < kNumMoves; ++move) {
        if (!(mask & (1u << move))) continue;
        children[count++] = WorkItem{apply_move(item.state, move_cubes[move]),
                                     item.prefix | (static_cast<u64>(move) << (kMovePackBits * g)),
                                     static_cast<u8>(g + 1), static_cast<u8>(next_face(move))};
    }
    return Expansion::Expanded;
}

namespace detail {

struct ExpandChunk {
    std::vector<WorkItem> next;  // children of this chunk's surviving nodes, in order
    u64 nodes = 0;               // nodes entered in this chunk
    bool found = false;          // the solved cube is among this chunk's nodes
    WorkItem solved{};           // the first such node (valid iff found)
};

// Enters the nodes items[begin, end) at depth g and collects their children.
template <class Policy>
void expand_chunk(const PatternTables& tables, const WorkItem* items, size_t begin, size_t end,
                  int threshold, u64 max_items, std::atomic<u64>& produced,
                  std::atomic<bool>& overflow, ExpandChunk& out) {
    u64 unflushed = 0;
    for (size_t i = begin; i < end; ++i) {
        if (overflow.load(std::memory_order_relaxed)) return;
        const WorkItem& item = items[i];
        ++out.nodes;
        WorkItem kids[kNumMoves];
        int n = 0;
        const Expansion e = expand_node<Policy>(tables, kMoves.m, item, threshold, kids, n);
        if (e == Expansion::Solved) {
            out.found = true;
            out.solved = item;
            return;
        }
        for (int k = 0; k < n; ++k) out.next.push_back(kids[k]);
        unflushed += static_cast<u64>(n);
        if (unflushed >= kFlushEvery) {
            if (produced.fetch_add(unflushed, std::memory_order_relaxed) + unflushed > max_items) {
                overflow.store(true, std::memory_order_relaxed);
                return;
            }
            unflushed = 0;
        }
    }
    if (unflushed != 0 &&
        produced.fetch_add(unflushed, std::memory_order_relaxed) + unflushed > max_items)
        overflow.store(true, std::memory_order_relaxed);
}

}  // namespace detail

// threads: number of CPU threads for large layers; 0 = all hardware threads, 1 = single-threaded.
template <class Policy>
Frontier build_frontier(const PatternTables& tables, const Cube& root, int threshold,
                        u64 target_items, u64 max_items = u64{8} << 20, int threads = 1) {
    Frontier f;
    const size_t max_threads =
        threads > 0 ? static_cast<size_t>(threads)
                    : std::max<size_t>(1, std::thread::hardware_concurrency());
    std::vector<WorkItem> layer{WorkItem{root, 0, 0, static_cast<u8>(kNoFace)}};
    int g = 0;
    while (layer.size() < target_items && g < threshold && g < kMaxSplitDepth) {
        const size_t workers =
            layer.size() < kParallelMinItems
                ? 1
                : std::max<size_t>(1, std::min(max_threads, layer.size() / kMinItemsPerThread));
        std::vector<detail::ExpandChunk> chunks(workers);
        std::atomic<u64> produced{0};
        std::atomic<bool> overflow{false};

        const auto run = [&](size_t w) {
            const size_t begin = layer.size() * w / workers;
            const size_t end = layer.size() * (w + 1) / workers;
            detail::expand_chunk<Policy>(tables, layer.data(), begin, end, threshold, max_items,
                                         produced, overflow, chunks[w]);
        };
        if (workers == 1) {
            run(0);
        } else {
            std::vector<std::thread> pool;
            for (size_t w = 1; w < workers; ++w) pool.emplace_back(run, w);
            run(0);
            for (std::thread& t : pool) t.join();
        }

        u64 nodes = 0, total = 0;
        for (const auto& c : chunks) {
            nodes += c.nodes;
            total += c.next.size();
        }
        for (const auto& c : chunks) {
            if (!c.found) continue;  // the first chunk (in layer order) holding the solved cube wins
            f.nodes_at_depth[g] += nodes;
            f.found = true;
            f.solution = path_of(c.solved);
            f.depth = g;
            return f;
        }
        if (overflow.load() || total > max_items) break;  // next layer too large: keep `layer`
        f.nodes_at_depth[g] += nodes;

        if (workers == 1) {
            layer = std::move(chunks[0].next);
        } else {
            // Concatenate in chunk order; the copies run in parallel (each chunk to its own offset).
            std::vector<WorkItem> next(total);
            std::vector<size_t> offset(workers + 1, 0);
            for (size_t w = 0; w < workers; ++w) offset[w + 1] = offset[w] + chunks[w].next.size();
            const auto copy = [&](size_t w) {
                std::copy(chunks[w].next.begin(), chunks[w].next.end(), next.begin() + offset[w]);
                std::vector<WorkItem>().swap(chunks[w].next);  // free the chunk early
            };
            std::vector<std::thread> pool;
            for (size_t w = 1; w < workers; ++w) pool.emplace_back(copy, w);
            copy(0);
            for (std::thread& t : pool) t.join();
            layer = std::move(next);
        }
        ++g;
    }
    f.items = std::move(layer);
    f.depth = g;
    return f;
}

}  // namespace cubegpu
