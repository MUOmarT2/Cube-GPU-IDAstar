// notation.hpp - parse and print move sequences in standard notation ("R U2 F' D L B").
// Host-only helpers for tools and tests. Move ids follow cube.hpp: face * 3 + {0: cw, 1: half, 2: ccw}.
#pragma once

#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "cube.hpp"

namespace cubegpu {

inline std::string move_name(int move) {
    static const char kFaces[] = "URFDLB";
    std::string s(1, kFaces[face_of(move)]);
    const int k = move % 3;
    if (k == 1) s += '2';
    else if (k == 2) s += '\'';
    return s;
}

inline std::string moves_to_string(const std::vector<int>& moves) {
    std::string out;
    for (size_t i = 0; i < moves.size(); ++i) {
        if (i) out += ' ';
        out += move_name(moves[i]);
    }
    return out;
}

// Parses whitespace-separated tokens. Returns nullopt on any unknown token.
inline std::optional<std::vector<int>> parse_moves(const std::string& text) {
    static const std::string kFaces = "URFDLB";
    std::vector<int> moves;
    std::istringstream in(text);
    std::string token;
    while (in >> token) {
        const size_t face = kFaces.find(token[0]);
        if (face == std::string::npos || token.size() > 2) return std::nullopt;
        int k = 0;
        if (token.size() == 2) {
            if (token[1] == '2') k = 1;
            else if (token[1] == '\'') k = 2;
            else return std::nullopt;
        }
        moves.push_back(static_cast<int>(face) * 3 + k);
    }
    return moves;
}

inline Cube apply_moves(Cube c, const std::vector<int>& moves) {
    for (int m : moves) c = apply_move(c, m);
    return c;
}

}  // namespace cubegpu
