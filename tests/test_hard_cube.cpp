// test_hard_cube.cpp - the "ask before the expensive iteration, else solve fast" logic (hard_cube.hpp).
#include <sstream>

#include "check.hpp"
#include "search/hard_cube.hpp"

using namespace cubegpu;

int main() {
    // duration formatting
    CHECK(duration_text(30 * 1000.0) == "30 s");
    CHECK(duration_text(10 * 60 * 1000.0) == "10 min");
    CHECK(duration_text(3.0 * 3600 * 1000.0) == "3.0 h");

    // the answer: scripted (--answer), typed, empty line, no input at all
    std::istringstream yes("y\n"), no("n\n"), empty("\n"), eof("");
    CHECK(ask_to_continue(19, 2.1e6, 0, yes));
    CHECK(!ask_to_continue(19, 2.1e6, 0, no));
    CHECK(!ask_to_continue(19, 2.1e6, 0, empty));
    CHECK(!ask_to_continue(19, 2.1e6, 0, eof));
    std::istringstream unused("");
    CHECK(ask_to_continue(19, 2.1e6, 'y', unused));
    CHECK(ask_to_continue(19, 2.1e6, 'Y', unused));
    CHECK(!ask_to_continue(19, 2.1e6, 'n', unused));
    CHECK(!ask_to_continue(17, 1000.0, 'x', unused));

    // the fallback solves a hard cube (the superflip needs 20 moves optimally)
    const Cube superflip = apply_moves(identity(), *parse_moves("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"));
    CHECK(fast_fallback(superflip, 19) == 0);
    return report();
}
