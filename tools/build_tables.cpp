// build_tables.cpp - builds the pattern databases on the CPU and saves them to disk.
//
//   build_tables [--out DIR] [--verify] [--force]
//
//   (default)  for each table: load DIR/<name> if it exists and is valid, otherwise build and save it
//   --verify   only check existing files (structure + depth histogram), never build
//   --force    rebuild and overwrite even if a valid file exists
//   --out DIR  output directory (default: ./tables)
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "pdb/corner_builder.hpp"
#include "pdb/edge6_builder.hpp"
#include "pdb/table_io.hpp"

using namespace cubegpu;

namespace {

struct Options {
    std::string out_dir = "tables";
    bool verify = false;
    bool force  = false;
};

struct TableSpec {
    const char* file_name;
    TableKind kind;
    u64 size;
    std::vector<u8> (*build)();
};

const TableSpec kSpecs[] = {
    {"corners.pdb", TableKind::Corners, kCornerTableSize, build_corner_table},
    {"edge6.pdb", TableKind::Edge6, kEdge6TableSize, build_edge6_table},
};

// Prints the depth histogram and checks the structure every valid table must have.
bool summarize(const char* name, const std::vector<u8>& table, u64 expected_size) {
    const std::vector<u64> histogram = depth_histogram(table);
    u64 total = 0;
    for (size_t d = 0; d < histogram.size(); ++d) {
        std::printf("    depth %2zu : %llu\n", d, static_cast<unsigned long long>(histogram[d]));
        total += histogram[d];
    }
    const bool ok = table.size() == expected_size && total == expected_size &&
                    !histogram.empty() && histogram[0] == 1;
    std::printf("  %s: %s (entries %llu, max depth %zu)\n", name, ok ? "OK" : "INVALID",
                static_cast<unsigned long long>(total), histogram.empty() ? 0 : histogram.size() - 1);
    return ok;
}

bool parse_args(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify") == 0) opt.verify = true;
        else if (std::strcmp(argv[i], "--force") == 0) opt.force = true;
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) opt.out_dir = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--out DIR] [--verify] [--force]\n", argv[0]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) return 2;

    std::error_code ec;
    std::filesystem::create_directories(opt.out_dir, ec);
    if (ec && !opt.verify) {
        std::fprintf(stderr, "cannot create %s: %s\n", opt.out_dir.c_str(), ec.message().c_str());
        return 1;
    }

    int exit_code = 0;
    for (const TableSpec& spec : kSpecs) {
        const std::string path = (std::filesystem::path(opt.out_dir) / spec.file_name).string();

        if (!opt.force) {
            if (auto existing = read_table(path, spec.kind, spec.size)) {
                std::printf("%s: found valid file\n", path.c_str());
                if (opt.verify && !summarize(spec.file_name, *existing, spec.size)) exit_code = 1;
                continue;
            }
        }
        if (opt.verify) {
            std::printf("%s: missing or invalid\n", path.c_str());
            exit_code = 1;
            continue;
        }

        std::printf("%s: building...\n", path.c_str());
        std::fflush(stdout);
        const auto start = std::chrono::steady_clock::now();
        const std::vector<u8> table = spec.build();
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("  built in %.1f s\n", seconds);
        if (!summarize(spec.file_name, table, spec.size)) { exit_code = 1; continue; }
        if (!write_table(path, spec.kind, table)) {
            std::fprintf(stderr, "failed to write %s\n", path.c_str());
            exit_code = 1;
            continue;
        }
        std::printf("  saved %s (%llu bytes)\n", path.c_str(),
                    static_cast<unsigned long long>(kTableHeaderBytes + table.size()));
    }
    return exit_code;
}
