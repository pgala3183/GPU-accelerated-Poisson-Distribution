# Unit tests via GoogleTest, fetched at configure time.
include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.15.2
)

# Use the shared C runtime on MSVC so gtest matches the rest of the project.
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest)

add_executable(tests
    test_main.cpp
    test_cpu_solvers.cpp
    test_multigrid.cpp
    test_gpu_jacobi.cpp
    test_gpu_rbgs.cpp
    test_gpu_multigrid.cpp)

target_link_libraries(tests PRIVATE
    common
    cpu_solvers
    gpu_solvers
    GTest::gtest_main)

# Resolve device symbols from the static CUDA library into the test executable.
set_target_properties(tests PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)

include(GoogleTest)
gtest_discover_tests(tests)
