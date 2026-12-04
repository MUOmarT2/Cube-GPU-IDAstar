// check.hpp - minimal test helpers shared by the host test executables.
// Each CHECK records a failure instead of aborting; use report() as the return value of main.
#pragma once

#include <cstdio>

inline int g_checks   = 0;
inline int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                        \
    } while (0)

inline int report() {
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
