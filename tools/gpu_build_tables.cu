// gpu_build_tables.cu - builds the pattern databases on the GPU and checks them against the CPU
// reference files written by build_tables.
//
//   gpu_build_tables [--out DIR]
//
// For each table: build on the GPU, print the depth histogram and timings, then compare byte by byte
// with DIR/<name> (default DIR = ./tables). Exit code 0 only if every table matches exactly.
// Run ./build_tables first so the reference files exist.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include "pdb/gpu_builder.cuh"
#include "pdb/table_io.hpp"

using namespace cubegpu;

namespace {

struct TableSpec {
    const char* file_name;
    TableKind kind;
    u32 size;
    GpuBuildResult (*build)();
};

const TableSpec kSpecs[] = {
    {"corners.pdb", TableKind::Corners, kCornerTableSize, build_pattern_table_gpu<CornerPattern>},
    {"edge6.pdb", TableKind::Edge6, kEdge6TableSize, build_pattern_table_gpu<Edge6Pattern>},
};

// Returns true if the GPU table matches the reference file exactly.
bool run_one(const TableSpec& spec, const std::string& dir) {
    const std::string path = (std::filesystem::path(dir) / spec.file_name).string();
    std::printf("%s\n", spec.file_name);

    const auto wall_start = std::chrono::steady_clock::now();
    const GpuBuildResult gpu_result = spec.build();
    const double wall_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - wall_start).count();

    u64 total = 0;
    for (size_t d = 0; d < gpu_result.histogram.size(); ++d) {
        std::printf("    depth %2zu : %llu\n", d,
                    static_cast<unsigned long long>(gpu_result.histogram[d]));
        total += gpu_result.histogram[d];
    }
    std::printf("  GPU BFS: %.1f ms in kernels, %.1f ms wall (incl. alloc and copy back), "
                "%llu entries reached\n",
                gpu_result.kernel_ms, wall_ms, static_cast<unsigned long long>(total));

    const auto reference = read_table(path, spec.kind, spec.size);
    if (!reference) {
        std::printf("  no valid reference file at %s (run ./build_tables first)\n", path.c_str());
        return false;
    }

    u64 mismatches = 0;
    u64 first_mismatch = 0;
    for (u64 i = 0; i < spec.size; ++i) {
        if (gpu_result.table[i] != (*reference)[i]) {
            if (mismatches == 0) first_mismatch = i;
            ++mismatches;
        }
    }
    if (mismatches == 0) {
        std::printf("  MATCH: all %u entries identical to %s\n", spec.size, path.c_str());
        return true;
    }
    std::printf("  MISMATCH: %llu entries differ (first at index %llu: gpu %d, reference %d)\n",
                static_cast<unsigned long long>(mismatches),
                static_cast<unsigned long long>(first_mismatch),
                static_cast<int>(gpu_result.table[first_mismatch]),
                static_cast<int>((*reference)[first_mismatch]));
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir = "tables";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) dir = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--out DIR]\n", argv[0]);
            return 2;
        }
    }

    int device_id = 0;  // the current device: pick one with CUDA_VISIBLE_DEVICES
    CUBEGPU_CUDA_CHECK(cudaGetDevice(&device_id));
    cudaDeviceProp prop{};
    CUBEGPU_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    std::printf("device: %s (cc %d.%d)\n\n", prop.name, prop.major, prop.minor);
    if (prop.major < 7) {
        std::fprintf(stderr, "%s has compute capability %d.%d; CubeGPU needs 7.0 (Volta) or newer\n",
                     prop.name, prop.major, prop.minor);
        return 1;
    }

    bool all_ok = true;
    for (const TableSpec& spec : kSpecs) all_ok = run_one(spec, dir) && all_ok;
    return all_ok ? 0 : 1;
}
