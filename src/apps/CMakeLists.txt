# Poisson seamless-cloning demo (Pérez et al.), reusing CPU multigrid.

add_executable(seamless_clone
    seamless_clone.cpp
    seamless_clone_main.cpp)

target_include_directories(seamless_clone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/stb)

target_link_libraries(seamless_clone PRIVATE cpu_solvers)

if(OpenMP_CXX_FOUND)
    target_link_libraries(seamless_clone PRIVATE OpenMP::OpenMP_CXX)
endif()
