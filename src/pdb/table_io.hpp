// table_io.hpp - on-disk format for pattern databases (1 byte per entry, plain, unpacked).
//
// File layout (little-endian), 24-byte header followed by `entry_count` bytes in index order:
//   bytes  0..3   magic "CGPU"
//   bytes  4..7   u32 format version
//   bytes  8..11  u32 table kind (TableKind)
//   bytes 12..15  u32 reserved (0)
//   bytes 16..23  u64 entry count
// Reads validate magic, version, kind, entry count and exact file size, so a wrong or truncated
// file is rejected instead of silently used. Writes go to "<path>.tmp" and are renamed into place,
// so a crash mid-write never leaves a half-written table under the final name.
#pragma once

#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include "cube/common.hpp"

namespace cubegpu {

// Edge6 is the original set (UR UF UL UB DR DF); the others are the sets of the heuristic lab (edge_set.hpp).
enum class TableKind : u32 { Corners = 1, Edge6 = 2, Edge6S0c = 3, Edge6S1 = 4, Edge6S1c = 5 };

constexpr char kTableMagic[4]    = {'C', 'G', 'P', 'U'};
constexpr u32  kTableVersion     = 1;
constexpr u64  kTableHeaderBytes = 24;

namespace detail {
struct FileCloser {
    void operator()(std::FILE* f) const { if (f) std::fclose(f); }
};
using FilePtr = std::unique_ptr<std::FILE, FileCloser>;
}  // namespace detail

// Returns true on success.
inline bool write_table(const std::string& path, TableKind kind, const std::vector<u8>& table) {
    const std::string tmp = path + ".tmp";
    bool ok = false;
    {
        detail::FilePtr f(std::fopen(tmp.c_str(), "wb"));
        if (!f) return false;
        const u32 version = kTableVersion;
        const u32 kind_value = static_cast<u32>(kind);
        const u32 reserved = 0;
        const u64 count = table.size();
        ok = std::fwrite(kTableMagic, 1, 4, f.get()) == 4 &&
             std::fwrite(&version, sizeof version, 1, f.get()) == 1 &&
             std::fwrite(&kind_value, sizeof kind_value, 1, f.get()) == 1 &&
             std::fwrite(&reserved, sizeof reserved, 1, f.get()) == 1 &&
             std::fwrite(&count, sizeof count, 1, f.get()) == 1 &&
             std::fwrite(table.data(), 1, table.size(), f.get()) == table.size();
        ok = (std::fflush(f.get()) == 0) && ok;
    }  // file closed here
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

// Returns the table, or nullopt if the file is missing, malformed, of another kind/version,
// has the wrong entry count, or has the wrong size.
inline std::optional<std::vector<u8>> read_table(const std::string& path, TableKind kind,
                                                 u64 expected_count) {
    std::error_code ec;
    const auto file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size != kTableHeaderBytes + expected_count) return std::nullopt;

    detail::FilePtr f(std::fopen(path.c_str(), "rb"));
    if (!f) return std::nullopt;

    char magic[4] = {};
    u32 version = 0, kind_value = 0, reserved = 0;
    u64 count = 0;
    if (std::fread(magic, 1, 4, f.get()) != 4 ||
        std::fread(&version, sizeof version, 1, f.get()) != 1 ||
        std::fread(&kind_value, sizeof kind_value, 1, f.get()) != 1 ||
        std::fread(&reserved, sizeof reserved, 1, f.get()) != 1 ||
        std::fread(&count, sizeof count, 1, f.get()) != 1)
        return std::nullopt;

    for (int i = 0; i < 4; ++i)
        if (magic[i] != kTableMagic[i]) return std::nullopt;
    if (version != kTableVersion || kind_value != static_cast<u32>(kind) ||
        count != expected_count)
        return std::nullopt;

    std::vector<u8> table(expected_count);
    if (std::fread(table.data(), 1, table.size(), f.get()) != table.size()) return std::nullopt;
    return table;
}

}  // namespace cubegpu
