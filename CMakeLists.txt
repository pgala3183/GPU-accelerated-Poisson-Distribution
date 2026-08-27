cmake_minimum_required(VERSION 3.18)

project(poisson
    VERSION 0.1.0
    DESCRIPTION "Poisson equation solver: CPU (OpenMP) and GPU (CUDA)"
    LANGUAGES CXX)

# --- CUDA -------------------------------------------------------------------
# Enable CUDA explicitly (as opposed to listing it in project(LANGUAGES ...)).
enable_language(CUDA)

# Target architecture. GTX 1650 is Turing (compute capability 7.5 -> sm_75),
# which is the minimum supported here. Override on the command line with
# -DCMAKE_CUDA_ARCHITECTURES=<xx> for a different GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

# --- Language standards -----------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# --- Output layout ----------------------------------------------------------
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# --- Dependencies -----------------------------------------------------------
find_package(OpenMP)

# --- Testing ----------------------------------------------------------------
enable_testing()

# --- Subprojects ------------------------------------------------------------
add_subdirectory(src/common)
add_subdirectory(src/cpu)
add_subdirectory(src/gpu)
add_subdirectory(src/apps)
add_subdirectory(benchmark)
add_subdirectory(tests)
