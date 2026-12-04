cmake_minimum_required(VERSION 3.23)
project(CubeGPU LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

# Header-only cube model (host/device portable).
add_library(cubegpu_cube INTERFACE)
target_include_directories(cubegpu_cube INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(cubegpu_cube INTERFACE Threads::Threads)
# Warning flags for the host C++ compiler only (nvcc does not take -Wall directly).
target_compile_options(cubegpu_cube INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall$<SEMICOLON>-Wextra>)

enable_testing()
add_executable(test_cube tests/test_cube.cpp)
target_link_libraries(test_cube PRIVATE cubegpu_cube)
add_test(NAME cube COMMAND test_cube)

# Table file format round trip (fast).
add_executable(test_table_io tests/test_table_io.cpp)
target_link_libraries(test_table_io PRIVATE cubegpu_cube)
add_test(NAME table_io COMMAND test_table_io)

# Tool: build the pattern databases on the CPU and save them to ./tables (not a test).
add_executable(build_tables tools/build_tables.cpp)
target_link_libraries(build_tables PRIVATE cubegpu_cube)

# CPU reference corner table builder (takes a while: ~88M states).
add_executable(test_pdb_corners tests/test_pdb_corners.cpp)
target_link_libraries(test_pdb_corners PRIVATE cubegpu_cube)
add_test(NAME pdb_corners COMMAND test_pdb_corners)

# CPU reference 6-edge table builder (~42M states).
add_executable(test_pdb_edges tests/test_pdb_edges.cpp)
target_link_libraries(test_pdb_edges PRIVATE cubegpu_cube)
add_test(NAME pdb_edges COMMAND test_pdb_edges)

# ---------------------------------------------------------------- CUDA targets ---
# Needs nvcc on PATH (for example from the conda env). Disable with -DCUBEGPU_BUILD_CUDA=OFF.
# GPU architecture: by default the GPU(s) in this machine ("native", CMake >= 3.24), otherwise
# every major architecture nvcc supports. Override with -DCMAKE_CUDA_ARCHITECTURES=86 (one card),
# "75;86;89" (several) or all-major (portable binary). Needs compute capability 7.0 (Volta) or newer.
option(CUBEGPU_BUILD_CUDA "Build CUDA targets" ON)
if(CUBEGPU_BUILD_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native)
      else()
        set(CMAKE_CUDA_ARCHITECTURES all-major)
      endif()
    endif()
    message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # GPU table builder; compares against the files written by build_tables.
    add_executable(gpu_build_tables tools/gpu_build_tables.cu)
    target_link_libraries(gpu_build_tables PRIVATE cubegpu_cube)
    target_compile_options(gpu_build_tables PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

    # GPU IDA* solver with per-stage timings (needs ./tables from build_tables).
    add_executable(solve_gpu tools/solve_gpu.cu)
    target_link_libraries(solve_gpu PRIVATE cubegpu_cube)
    target_compile_options(solve_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  else()
    message(STATUS "CUDA compiler not found: skipping CUDA targets")
  endif()
endif()

# ---------------------------------------------------------------- search (CPU) ---
add_executable(test_canonical tests/test_canonical.cpp)
target_link_libraries(test_canonical PRIVATE cubegpu_cube)
add_test(NAME canonical COMMAND test_canonical)

# Needs ./tables from build_tables (run it from the project directory).
add_executable(test_ida_cpu tests/test_ida_cpu.cpp)
target_link_libraries(test_ida_cpu PRIVATE cubegpu_cube)
add_test(NAME ida_cpu COMMAND test_ida_cpu WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(solve_cpu tools/solve_cpu.cpp)
target_link_libraries(solve_cpu PRIVATE cubegpu_cube)

# Fast non-optimal solver (two-phase algorithm); needs no tables.
add_executable(solve_fast tools/solve_fast.cpp)
target_link_libraries(solve_fast PRIVATE cubegpu_cube)

add_executable(test_two_phase tests/test_two_phase.cpp)
target_link_libraries(test_two_phase PRIVATE cubegpu_cube)
add_test(NAME two_phase COMMAND test_two_phase)

add_executable(test_hard_cube tests/test_hard_cube.cpp)
target_link_libraries(test_hard_cube PRIVATE cubegpu_cube)
add_test(NAME hard_cube COMMAND test_hard_cube)

# CPU harness for the GPU search logic (frontier + iterative subtree search vs recursive reference).
# Needs ./tables from build_tables.
add_executable(test_subtree_cpu tests/test_subtree_cpu.cpp)
target_link_libraries(test_subtree_cpu PRIVATE cubegpu_cube)
add_test(NAME subtree_cpu COMMAND test_subtree_cpu WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# Group-cooperative search (CPU emulation of the warp kernel's algorithm).
add_executable(test_warp_search_cpu tests/test_warp_search_cpu.cpp)
target_link_libraries(test_warp_search_cpu PRIVATE cubegpu_cube)
add_test(NAME warp_search_cpu COMMAND test_warp_search_cpu WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# Tail table (cubes within k <= 5 moves of solved) and the searches that use it.
add_executable(test_tail_table tests/test_tail_table.cpp)
target_link_libraries(test_tail_table PRIVATE cubegpu_cube)
add_test(NAME tail_table COMMAND test_tail_table WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# Child-delta tables (S1Sym): entries, child_exceeds and the group search with them.
add_executable(test_delta_tables tests/test_delta_tables.cpp)
target_link_libraries(test_delta_tables PRIVATE cubegpu_cube)
add_test(NAME delta_tables COMMAND test_delta_tables WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# Packed search state (word-wide moves and indices) against the Cube model.
add_executable(test_packed_cube tests/test_packed_cube.cpp)
target_link_libraries(test_packed_cube PRIVATE cubegpu_cube)
add_test(NAME packed_cube COMMAND test_packed_cube)

# Symmetry (inverse, central mirror) and the heuristic lab.
add_executable(test_symmetry tests/test_symmetry.cpp)
target_link_libraries(test_symmetry PRIVATE cubegpu_cube)
add_test(NAME symmetry COMMAND test_symmetry)

add_executable(test_s1_heuristic tests/test_s1_heuristic.cpp)
target_link_libraries(test_s1_heuristic PRIVATE cubegpu_cube)
add_test(NAME s1_heuristic COMMAND test_s1_heuristic WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(heuristic_lab tools/heuristic_lab.cpp)
target_link_libraries(heuristic_lab PRIVATE cubegpu_cube)
