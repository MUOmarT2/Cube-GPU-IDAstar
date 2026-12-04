// demo_moves.cpp - shows how moves change the cubie arrays.
#include "cube/print.hpp"

using namespace cubegpu;

int main() {
    constexpr int U = 0, R = 3;
    Cube c = identity();
    print_cube(c, "solved");
    c = apply_move(c, R);
    print_cube(c, "after R");
    c = apply_move(c, U);
    print_cube(c, "after R U");
    return 0;
}
