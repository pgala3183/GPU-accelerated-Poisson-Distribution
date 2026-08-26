#pragma once

// Shared problem definition for the Poisson solver.
//
// This header holds grid geometry, problem setup, and I/O declarations that are
// common to every backend (CPU and GPU). It must remain free of any CPU- or
// GPU-specific code so that both solver families can depend on it.
//
// NOTE: skeleton only — no solver logic yet.

namespace poisson {

// Uniform 2D Cartesian grid describing the discretized domain.
struct Grid {
    int nx = 0;      // number of interior points in x
    int ny = 0;      // number of interior points in y
    double dx = 0.0; // grid spacing in x
    double dy = 0.0; // grid spacing in y
};

// Returns the project version string. Used as a trivial link/sanity check
// while the real API is still being built out.
const char* version();

}  // namespace poisson
