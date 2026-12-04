// heuristic_lab.cpp - compare heuristic variants by the number of search nodes (CPU, no GPU needed).
//
//   heuristic_lab [--tables DIR] [--scrambles N] [--length L] [--seed S]
//
// Loads the corner table and the original 6-edge table (run build_tables first). Builds, in
// parallel and only if missing, three more edge tables and saves them next to the others:
//   edge6_s0c.pdb (the other six edges), edge6_s1.pdb, edge6_s1c.pdb (see src/pdb/edge_set.hpp).
// Then solves N random scrambles of length L optimally with every heuristic variant and prints, per
// variant, the total node count (the thing a stronger heuristic reduces) next to the number of table
// lookups per node (the thing it increases) and the CPU time. Every variant must find the same
// optimal length; any difference is reported and the exit code is 1.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "cube/notation.hpp"
#include "pdb/edge_set.hpp"
#include "pdb/table_io.hpp"
#include "search/ida_cpu.hpp"
#include "search/lab_heuristics.hpp"
#include "util/timer.hpp"

using namespace cubegpu;
namespace fs = std::filesystem;

namespace {

struct Options {
    std::string dir = "tables";
    int scrambles = 8;
    int length = 13;
    u32 seed = 2024;
};

u32 lcg(u32& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

// Random scramble of `length` moves without immediate same-face repeats.
std::vector<int> random_scramble(u32& seed, int length) {
    std::vector<int> moves;
    int last_face = -1;
    while (static_cast<int>(moves.size()) < length) {
        const int move = static_cast<int>(lcg(seed) % kNumMoves);
        if (face_of(move) == last_face) continue;
        last_face = face_of(move);
        moves.push_back(move);
    }
    return moves;
}

// Loads dir/name, or builds it with the CPU reference BFS and saves it.
struct TableJob {
    const char* file;
    TableKind kind;
    const EdgeSet* set;
    std::vector<u8> table;
    bool built = false;
    double build_seconds = 0.0;
};

void load_or_build(const std::string& dir, TableJob& job) {
    const std::string path = (fs::path(dir) / job.file).string();
    if (auto existing = read_table(path, job.kind, kEdge6TableSize)) {
        job.table = std::move(*existing);
        return;
    }
    const Timer timer;
    job.table = build_edge_set_table(*job.set);
    job.build_seconds = timer.seconds();
    job.built = true;
    if (!write_table(path, job.kind, job.table)) std::fprintf(stderr, "warning: could not save %s\n", path.c_str());
}

struct VariantResult {
    const char* name = "";
    int lookups = 0, tables = 0;
    u64 nodes = 0;
    double seconds = 0.0;
    double sum_h_root = 0.0;
    bool lengths_ok = true;
};

template <class Policy>
VariantResult run_variant(const LabTables& tables, const std::vector<Cube>& roots,
                          const std::vector<size_t>& reference_lengths) {
    VariantResult r;
    r.name = Policy::kName;
    r.lookups = Policy::kLookups;
    r.tables = Policy::kTables;
    for (size_t i = 0; i < roots.size(); ++i) {
        const SolveResult s = solve<Policy, LabTables>(tables, roots[i]);
        r.nodes += s.total_nodes();
        r.seconds += s.seconds;
        r.sum_h_root += Policy::eval(tables, roots[i]);
        if (!s.found || (!reference_lengths.empty() && s.moves.size() != reference_lengths[i]) ||
            !equal(apply_moves(roots[i], s.moves), identity()))
            r.lengths_ok = false;
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tables" && i + 1 < argc) opt.dir = argv[++i];
        else if (arg == "--scrambles" && i + 1 < argc) opt.scrambles = std::atoi(argv[++i]);
        else if (arg == "--length" && i + 1 < argc) opt.length = std::atoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) opt.seed = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else {
            std::fprintf(stderr, "usage: %s [--tables DIR] [--scrambles N] [--length L] [--seed S]\n", argv[0]);
            return 2;
        }
    }

    const auto corners = read_table((fs::path(opt.dir) / "corners.pdb").string(), TableKind::Corners, kCornerTableSize);
    const auto e0 = read_table((fs::path(opt.dir) / "edge6.pdb").string(), TableKind::Edge6, kEdge6TableSize);
    if (!corners || !e0) {
        std::fprintf(stderr, "missing or invalid corners.pdb / edge6.pdb in %s (run ./build_tables)\n", opt.dir.c_str());
        return 1;
    }

    // Extra tables: load, or build the missing ones in parallel.
    std::vector<TableJob> jobs = {{"edge6_s0c.pdb", TableKind::Edge6S0c, &kSetS0c, {}},
                                  {"edge6_s1.pdb", TableKind::Edge6S1, &kSetS1, {}},
                                  {"edge6_s1c.pdb", TableKind::Edge6S1c, &kSetS1c, {}}};
    std::vector<std::thread> workers;
    for (TableJob& job : jobs) workers.emplace_back([&opt, &job] { load_or_build(opt.dir, job); });
    for (std::thread& w : workers) w.join();
    for (const TableJob& job : jobs)
        std::printf("%s: %s\n", job.file, job.built ? "built and saved" : "loaded");
    for (const TableJob& job : jobs)
        if (job.built) std::printf("  built in %.0f s\n", job.build_seconds);
    const LabTables tables{corners->data(), e0->data(), jobs[0].table.data(), jobs[1].table.data(), jobs[2].table.data()};

    // Validation of the symmetry argument on the tables themselves: the S1 table answers for S1c
    // through mirror_central, so the separately built S1c table must agree everywhere we look.
    {
        u32 seed = 31337;
        u64 checked = 0, bad = 0;
        for (int i = 0; i < 300000; ++i) {
            Cube c = identity();
            const int len = 1 + static_cast<int>(lcg(seed) % 60);
            for (int k = 0; k < len; ++k) c = apply_move(c, static_cast<int>(lcg(seed) % kNumMoves));
            ++checked;
            if (lab::E1c(tables, c) != lab::E1(tables, mirror_central(c))) ++bad;
        }
        std::printf("symmetry check: S1c table == S1 table on the mirrored state for %llu of %llu random states\n",
                    static_cast<unsigned long long>(checked - bad), static_cast<unsigned long long>(checked));
        if (bad) return 1;
    }

    // Scrambles.
    u32 seed = opt.seed;
    std::vector<Cube> roots;
    for (int i = 0; i < opt.scrambles; ++i)
        roots.push_back(apply_moves(identity(), random_scramble(seed, opt.length)));

    std::printf("\n%d scrambles of %d moves (seed %u)\n", opt.scrambles, opt.length, opt.seed);
    std::vector<size_t> reference_lengths;
    for (const Cube& root : roots) reference_lengths.push_back(solve<LabBaseline, LabTables>(tables, root).moves.size());
    std::printf("optimal lengths:");
    for (size_t len : reference_lengths) std::printf(" %zu", len);
    std::printf("\n\n");

    std::vector<VariantResult> results;
    results.push_back(run_variant<LabBaseline>(tables, roots, reference_lengths));
    results.push_back(run_variant<LabS1Only>(tables, roots, reference_lengths));
    results.push_back(run_variant<LabInverseS0>(tables, roots, reference_lengths));
    results.push_back(run_variant<LabS1Sym>(tables, roots, reference_lengths));
    results.push_back(run_variant<LabS1Sep>(tables, roots, reference_lengths));
    results.push_back(run_variant<LabTwoTablesS0>(tables, roots, reference_lengths));
    results.push_back(run_variant<LabS1SymCornerInv>(tables, roots, reference_lengths));
    results.push_back(run_variant<LabS1SymInverse>(tables, roots, reference_lengths));
    results.push_back(run_variant<LabTwoTablesInverse>(tables, roots, reference_lengths));

    const VariantResult& base = results[0];
    std::printf("%-36s %7s %6s %14s %8s %9s %9s %7s\n", "variant", "lookups", "tables", "nodes", "vs base",
                "CPU s", "vs base", "mean h");
    bool all_ok = true;
    for (const VariantResult& r : results) {
        std::printf("%-36s %7d %6d %14llu %7.2fx %9.2f %8.2fx %7.2f%s\n", r.name, r.lookups, r.tables,
                    static_cast<unsigned long long>(r.nodes),
                    r.nodes ? static_cast<double>(base.nodes) / static_cast<double>(r.nodes) : 0.0, r.seconds,
                    r.seconds > 0 ? base.seconds / r.seconds : 0.0, r.sum_h_root / opt.scrambles,
                    r.lengths_ok ? "" : "  LENGTH MISMATCH");
        all_ok = all_ok && r.lengths_ok;
    }
    std::printf("\n'vs base' columns: how many times fewer nodes / less CPU time than the current heuristic "
                "(below 1.00x = worse).\nCPU time includes per-node cost on THIS machine; the GPU per-node "
                "cost differs, so use the node column for the strength of the heuristic.\n");
    // The symmetric complement must give exactly the same search as a separate table.
    const bool same_search = results[3].nodes == results[4].nodes;
    std::printf("S1 via symmetry vs S1 with its own complement table: %s\n",
                same_search ? "identical node counts, as the symmetry argument predicts" : "DIFFER (bug)");
    return (all_ok && same_search) ? 0 : 1;
}
