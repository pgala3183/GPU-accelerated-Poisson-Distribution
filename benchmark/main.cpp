#include <cstdio>

#include "grid.hpp"

// Benchmark harness entry point (skeleton).
//
// Will eventually time the CPU and GPU solvers across a range of grid sizes
// and emit CSV to results/ for the plotting scripts.
int main() {
    std::printf("benchmark harness skeleton (%s)\n", poisson::version());
    return 0;
}
