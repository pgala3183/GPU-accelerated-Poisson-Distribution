#pragma once

// Shared problem definition for the Poisson solver.
//
// This header holds grid geometry, field storage, and generic grid utilities
// that are common to every backend (CPU and GPU). It must remain free of any
// CPU- or GPU-specific solver code so both solver families can depend on it.

#include <cstddef>
#include <vector>

namespace poisson {

// Uniform 2D grid of a scalar field on the unit square [0, 1] x [0, 1] with
// Dirichlet boundaries.
//
// nx and ny are the TOTAL number of grid points per dimension, including the
// two boundary points. Interior unknowns are therefore the indices
// 1 .. nx-2 (in x) and 1 .. ny-2 (in y). Values are stored row-major with the
// x index contiguous, i.e. element (i, j) lives at data[j * nx + i].
struct Grid {
    int nx = 0;               // total points in x (incl. boundaries)
    int ny = 0;               // total points in y (incl. boundaries)
    double dx = 0.0;          // grid spacing in x
    double dy = 0.0;          // grid spacing in y
    std::vector<double> data; // size nx * ny, row-major

    Grid() = default;
    Grid(int nx, int ny, double dx, double dy);

    double& operator()(int i, int j) {
        return data[static_cast<std::size_t>(j) * nx + i];
    }
    double operator()(int i, int j) const {
        return data[static_cast<std::size_t>(j) * nx + i];
    }

    // Physical coordinates of grid point (i, j) on the unit square.
    double x(int i) const { return i * dx; }
    double y(int j) const { return j * dy; }
};

// Allocate an nx-by-ny grid on the unit square (dx = 1/(nx-1), dy = 1/(ny-1))
// with every value initialized to zero.
Grid make_unit_square_grid(int nx, int ny);

// Root-mean-square norm over interior points: sqrt( (1/N) * sum_interior v^2 ),
// where N is the number of interior points.
double interior_rms(const Grid& v);

// Root-mean-square norm of (a - b) over interior points; a and b must have the
// same dimensions.
double interior_rms_diff(const Grid& a, const Grid& b);

// Returns the project version string.
const char* version();

}  // namespace poisson
