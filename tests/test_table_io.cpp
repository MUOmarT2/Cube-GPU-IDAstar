// test_table_io.cpp - round trip and rejection tests for the on-disk table format (fast, synthetic data).
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "check.hpp"
#include "pdb/table_io.hpp"

using namespace cubegpu;
namespace fs = std::filesystem;

int main() {
    const std::string path = "test_table_io.tmp.pdb";
    fs::remove(path);

    std::vector<u8> table(1000);
    for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<u8>((i * 7) % 12);

    // Round trip, and no leftover temporary file.
    CHECK(write_table(path, TableKind::Corners, table));
    CHECK(!fs::exists(path + ".tmp"));
    CHECK(fs::file_size(path) == kTableHeaderBytes + table.size());
    auto loaded = read_table(path, TableKind::Corners, table.size());
    CHECK(loaded.has_value());
    CHECK(loaded.has_value() && *loaded == table);

    // Rejections: wrong kind, wrong entry count, missing file.
    CHECK(!read_table(path, TableKind::Edge6, table.size()).has_value());
    CHECK(!read_table(path, TableKind::Corners, table.size() + 1).has_value());
    CHECK(!read_table("does_not_exist.pdb", TableKind::Corners, table.size()).has_value());

    // Rejection: truncated file.
    fs::resize_file(path, fs::file_size(path) - 1);
    CHECK(!read_table(path, TableKind::Corners, table.size()).has_value());

    // Rejection: corrupted magic (rewrite, then flip the first byte in place).
    CHECK(write_table(path, TableKind::Corners, table));
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(0);
        f.put('X');
    }
    CHECK(!read_table(path, TableKind::Corners, table.size()).has_value());

    // Overwriting an existing file works.
    std::vector<u8> other(1000, 3);
    CHECK(write_table(path, TableKind::Corners, other));
    auto reloaded = read_table(path, TableKind::Corners, other.size());
    CHECK(reloaded.has_value() && *reloaded == other);

    fs::remove(path);
    return report();
}
