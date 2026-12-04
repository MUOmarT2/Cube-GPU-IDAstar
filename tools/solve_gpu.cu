// solve_gpu.cu - solve a scrambled cube optimally on the GPU, with timings.
//
//   solve_gpu "R U2 F' D L B" [--tables DIR] [--heuristic both|corners|edges|s1sym|s1inv]
//             [--frontier N] [--cpu-frontier N] [--max-frontier N] [--frontier-threads N] [--kernel warp|thread] [--start-threshold N] [--tail-depth K] [--delta|--no-delta] [--no-depth-stats] [--compare]
//             [--ask-after N] [--answer y|n]
//
// The argument is the SCRAMBLE (moves applied to a solved cube); the tool prints an optimal solution
// and, per IDA* iteration, the frontier size, node counts and where the time went:
//   frontier ms : CPU, building the frontier        copy-in ms  : items to the GPU
//   kernel ms   : GPU search                        copy-out ms : result back
//   --compare   : also run the CPU reference and check solution length and (for every iteration but
//                 the last) the per-depth node counts; exit code 1 on any mismatch.
// Hard cubes: when the iteration with threshold N (--ask-after, default 19) finishes without a solution,
// the cube needs more than N moves and the next iteration is about 12x longer (hours for N = 19). The tool
// then asks whether to continue the optimal search; if not, it prints a fast NON-optimal solution
// (two-phase algorithm, milliseconds). --answer y|n gives the answer without asking (with no input at all
// the answer is n); --ask-after 0 never asks.
// Needs tables/corners.pdb and tables/edge6.pdb (run build_tables first).
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

#include "cube/notation.hpp"
#include "pdb/table_io.hpp"
#include "search/gpu_solver.cuh"
#include "search/heuristic_s1.hpp"
#include "search/ida_cpu.hpp"
#include "search/hard_cube.hpp"
#include "util/timer.hpp"

using namespace cubegpu;

namespace {

struct Options {
    std::string scramble;
    std::string dir = "tables";
    std::string heuristic = "both";
    u64 frontier = 0;
    u64 cpu_frontier = 20000;
    u64 max_frontier = u64{8} << 20;
    int frontier_threads = 0;
    int start_threshold = 0;
    bool per_depth = true;
    bool warp = true;
    bool compare = false;
    bool delta = true;           // child-delta tables (s1sym + warp kernel + no tail table); --no-delta turns off
    bool delta_explicit = false; // --delta given: an unsupported combination is an error, not a silent fallback
    int tail_depth = 0;  // --tail-depth k: tail table of states within k moves of solved (0 = off)
    int ask_after = 19;  // --ask-after N: ask before the iteration after threshold N (0 = never ask)
    char answer = 0;     // --answer y|n: skip the question
};



double mnodes_per_s(u64 nodes, double ms) {
    return ms > 0.0 ? static_cast<double>(nodes) / (ms * 1000.0) : 0.0;
}

template <class Policy>
int run(const Options& opt, const PatternTables& host, const DeviceTables& device, const Cube& root,
        const std::vector<int>& scramble) {
    std::printf("scramble: %s\nheuristic: %s%s, h(root) = %d, kernel: %s\n", moves_to_string(scramble).c_str(),
                Policy::kName, opt.delta ? " (child-delta tables)" : "", static_cast<int>(Policy::eval(host, root)), opt.warp ? "warp (group-cooperative)" : "thread");

    GpuSolveOptions options;
    options.frontier_target = opt.frontier;
    options.cpu_frontier_target = opt.cpu_frontier;
    options.max_frontier_items = opt.max_frontier;
    options.frontier_threads = opt.frontier_threads;
    options.per_depth_stats = opt.per_depth;
    options.warp_kernel = opt.warp;
    options.min_threshold = opt.start_threshold;
    // Rows are printed as each iteration finishes (a hard cube can take hours).
    std::printf("\n  thr  frontier(d:items)        nodes  cpu ms  copy-in ms  expand ms  kernel ms  copy-out ms"
                "  kernel Mnodes/s\n");
    options.on_iteration = [](const GpuIteration& it) {
        std::printf("  %3d  %2d:%-14llu %12llu %7.2f %11.2f %10.2f %10.2f %12.2f %16.1f\n", it.threshold,
                    it.frontier_depth, static_cast<unsigned long long>(it.frontier_size),
                    static_cast<unsigned long long>(it.nodes()), it.frontier_ms, it.copy_in_ms,
                    it.expand_ms, it.kernel_ms, it.copy_out_ms, mnodes_per_s(it.nodes_kernel, it.kernel_ms));
        std::fflush(stdout);
    };
    if (opt.ask_after > 0)
        options.should_continue = [&opt](const GpuIteration& it) {
            return it.threshold != opt.ask_after || ask_to_continue(it.threshold, it.wall_ms, opt.answer, std::cin);
        };
    const GpuSolveResult gpu = solve_gpu<Policy>(host, device, root, options);
    if (gpu.stopped) return fast_fallback(root, gpu.iterations.back().threshold);

    double frontier_ms = 0, copy_ms = 0, expand_ms = 0;
    for (const GpuIteration& it : gpu.iterations) {
        frontier_ms += it.frontier_ms;
        expand_ms += it.expand_ms;
        copy_ms += it.copy_in_ms + it.copy_out_ms;
    }
    if (!gpu.found) { std::printf("no solution found\n"); return 1; }

    std::printf("\nsolution (%zu moves): %s\n", gpu.moves.size(), moves_to_string(gpu.moves).c_str());
    std::printf("total: %llu nodes in %.2f ms wall (CPU frontier %.2f, copies %.2f, GPU expand %.2f, GPU kernel %.2f)\n",
                static_cast<unsigned long long>(gpu.total_nodes()), gpu.total_ms, frontier_ms, copy_ms,
                expand_ms, gpu.kernel_ms());
    std::printf("kernel throughput: %.1f Mnodes/s (%llu nodes in the kernel); end-to-end: %.1f Mnodes/s\n",
                mnodes_per_s(gpu.kernel_nodes(), gpu.kernel_ms()),
                static_cast<unsigned long long>(gpu.kernel_nodes()),
                mnodes_per_s(gpu.total_nodes(), gpu.total_ms));
    std::printf("tables uploaded once in %.1f ms (not included above)\n", device.upload_ms);

    bool ok = equal(apply_moves(root, gpu.moves), identity());
    std::printf("solution check: %s\n", ok ? "solves the cube" : "DOES NOT solve the cube");

    if (opt.compare) {
        const SolveResult cpu = solve<Policy>(host, root);
        std::printf("\nCPU reference: %zu moves, %llu nodes in %.2f ms (%.1f Mnodes/s) -> GPU is %.1fx faster end-to-end\n",
                    cpu.moves.size(), static_cast<unsigned long long>(cpu.total_nodes()),
                    cpu.seconds * 1e3, mnodes_per_s(cpu.total_nodes(), cpu.seconds * 1e3),
                    gpu.total_ms > 0 ? cpu.seconds * 1e3 / gpu.total_ms : 0.0);
        bool same = cpu.found && cpu.moves.size() == gpu.moves.size() &&
                    cpu.iterations.size() == gpu.iterations.size();
        // Non-final iterations search the whole pruned tree: node counts must match exactly. (The
        // final one stops at the first solution, so the GPU can differ there.)
        for (size_t i = 0; same && opt.per_depth && i + 1 < gpu.iterations.size(); ++i)
            for (int d = 0; d <= kMaxSolveDepth && d <= gpu.iterations[i].threshold - opt.tail_depth; ++d)
                if (gpu.iterations[i].nodes_at_depth[d] != cpu.iterations[i].nodes_at_depth[d]) same = false;
        std::printf("comparison: %s\n", same ? "MATCH (length, iterations, per-depth counts down to depth threshold - tail depth, all but the last iteration)"
                                             : "MISMATCH");
        ok = ok && same;
    }
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tables" && i + 1 < argc) opt.dir = argv[++i];
        else if (arg == "--heuristic" && i + 1 < argc) opt.heuristic = argv[++i];
        else if (arg == "--frontier" && i + 1 < argc) opt.frontier = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--cpu-frontier" && i + 1 < argc) opt.cpu_frontier = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--max-frontier" && i + 1 < argc) opt.max_frontier = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--frontier-threads" && i + 1 < argc) opt.frontier_threads = std::atoi(argv[++i]);
        else if (arg == "--start-threshold" && i + 1 < argc) opt.start_threshold = std::atoi(argv[++i]);
        else if (arg == "--kernel" && i + 1 < argc) {
            const std::string k = argv[++i];
            if (k != "thread" && k != "warp") { std::fprintf(stderr, "--kernel thread|warp\n"); return 2; }
            opt.warp = k == "warp";
        }
        else if (arg == "--tail-depth" && i + 1 < argc) opt.tail_depth = std::atoi(argv[++i]);
        else if (arg == "--delta") opt.delta = opt.delta_explicit = true;
        else if (arg == "--no-delta") opt.delta = false;
        else if (arg == "--no-depth-stats") opt.per_depth = false;
        else if (arg == "--compare") opt.compare = true;
        else if (arg == "--ask-after" && i + 1 < argc) opt.ask_after = std::atoi(argv[++i]);
        else if (arg == "--answer" && i + 1 < argc) opt.answer = argv[++i][0];
        else if (opt.scramble.empty() && arg[0] != '-') opt.scramble = arg;
        else {
            std::fprintf(stderr,
                         "usage: %s \"R U2 F'\" [--tables DIR] [--heuristic both|corners|edges|s1sym|s1inv] "
                         "[--frontier N] [--cpu-frontier N] [--max-frontier N] [--frontier-threads N] [--kernel warp|thread] [--start-threshold N] [--tail-depth K] [--delta|--no-delta] [--no-depth-stats] [--compare] [--ask-after N] [--answer y|n]\n", argv[0]);
            return 2;
        }
    }
    const auto scramble = parse_moves(opt.scramble);
    if (!scramble) { std::fprintf(stderr, "cannot parse scramble: %s\n", opt.scramble.c_str()); return 2; }

    const Timer load_timer;
    const auto corners = read_table((std::filesystem::path(opt.dir) / "corners.pdb").string(),
                                    TableKind::Corners, kCornerTableSize);
    // s1sym uses the S1 edge table (edge6_s1.pdb, built by heuristic_lab); the others the original one.
    const bool use_s1 = opt.heuristic == "s1sym" || opt.heuristic == "s1inv";
    const auto edges = read_table((std::filesystem::path(opt.dir) / (use_s1 ? "edge6_s1.pdb" : "edge6.pdb")).string(),
                                  use_s1 ? TableKind::Edge6S1 : TableKind::Edge6, kEdge6TableSize);
    if (!corners || !edges) {
        std::fprintf(stderr, "missing or invalid tables in %s (run ./build_tables)\n", opt.dir.c_str());
        return 1;
    }
    std::printf("tables loaded from disk in %.1f ms\n", load_timer.millis());
    const PatternTables host{corners->data(), edges->data()};

    int device_id = 0;  // the current device: pick one with CUDA_VISIBLE_DEVICES
    CUBEGPU_CUDA_CHECK(cudaGetDevice(&device_id));
    cudaDeviceProp prop{};
    CUBEGPU_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    std::printf("device: %s (cc %d.%d, %d SMs, L2 %d KB, %.1f GB); CPU threads available: %u\n", prop.name,
                prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1024,
                prop.totalGlobalMem / 1e9, std::thread::hardware_concurrency());
    if (prop.major < 7) {
        std::fprintf(stderr, "%s has compute capability %d.%d; CubeGPU needs 7.0 (Volta) or newer\n",
                     prop.name, prop.major, prop.minor);
        return 1;
    }
    if (opt.tail_depth < 0 || opt.tail_depth > kMaxTailDepth) {
        std::fprintf(stderr, "--tail-depth must be 0..%d\n", kMaxTailDepth);
        return 2;
    }
    const Timer tail_timer;
    const TailTable tail = build_tail_table(opt.tail_depth);
    std::printf("tail table: depth %d, %zu states, built in %.1f ms\n", opt.tail_depth, tail.states, tail_timer.millis());
    DeviceTables device = upload_tables(*corners, *edges, &tail);
    if (opt.delta && (opt.heuristic != "s1sym" || opt.tail_depth != 0 || !opt.warp)) {
        if (opt.delta_explicit) {
            std::fprintf(stderr, "--delta needs --heuristic s1sym, --tail-depth 0 and the warp kernel\n");
            return 2;
        }
        opt.delta = false;  // default: only where it applies
    }
    if (opt.delta) {
        const double ms = add_delta_tables(device);
        std::printf("child-delta tables built on the GPU in %.1f ms (%.0f MB)\n", ms,
                    (kCornerTableSize + kEdge6TableSize) * sizeof(u64) / 1048576.0);
    }

    const Cube root = apply_moves(identity(), *scramble);
    if (opt.heuristic == "both") return run<HeuristicBoth>(opt, host, device, root, *scramble);
    if (opt.heuristic == "corners") return run<HeuristicCornersOnly>(opt, host, device, root, *scramble);
    if (opt.heuristic == "edges") return run<HeuristicEdgesOnly>(opt, host, device, root, *scramble);
    if (opt.heuristic == "s1sym") return run<HeuristicS1Sym>(opt, host, device, root, *scramble);
    if (opt.heuristic == "s1inv") return run<HeuristicS1Inverse>(opt, host, device, root, *scramble);
    std::fprintf(stderr, "unknown heuristic '%s' (both|corners|edges|s1sym|s1inv)\n", opt.heuristic.c_str());
    return 2;
}
