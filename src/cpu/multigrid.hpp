#pragma once

#include <vector>

#include "grid.hpp"

namespace poisson::cpu {

// Outcome of a multigrid solve.
struct MultigridResult {
    int cycles = 0;                  // V-cycles performed
    double residual = 0.0;           // final residual L2 norm
    double initial_residual = 0.0;   // residual of the initial guess
    bool converged = false;          // residual <= tol before max_cycles
    // Geometric-mean residual reduction per V-cycle:
    //     (residual / initial_residual) ^ (1 / cycles).
    // A standard multigrid quality metric; textbook value is around 0.1.
    double convergence_factor = 0.0;
};

// Geometric multigrid V-cycle solver for the discrete Poisson problem
// -laplacian(u) = f with Dirichlet boundary conditions.
//
// Vertex-centered grids nest only when the number of intervals is a power of
// two, so nx and ny must satisfy (nx - 1) and (ny - 1) being powers of two
// (e.g. nx = 2^k + 1). The hierarchy is coarsened by halving the intervals at
// each level down to the coarsest sensible grid. Construct once for a given
// size and reuse across solves.
class Multigrid {
public:
    Multigrid(int nx, int ny, int nu_pre = 2, int nu_post = 2);

    // Solve A u = f. On entry u holds the initial guess and the (fixed) boundary
    // values; on return it holds the solution. u/f must match the constructed
    // grid size.
    MultigridResult solve(Grid& u, const Grid& f, double tol,
                          int max_cycles = 100);

    int num_levels() const { return static_cast<int>(levels_.size()); }

    // Grid size (points per dimension) at each level, finest first.
    std::vector<int> level_sizes() const;

private:
    void v_cycle(int level);

    struct Level {
        Grid u;  // solution (finest) or correction (coarser levels)
        Grid f;  // right-hand side
        Grid r;  // residual scratch
    };

    std::vector<Level> levels_;
    int nu_pre_;
    int nu_post_;
};

// --- Grid-transfer operators (exposed for reuse / testing) ------------------

// Full-weighting restriction: transfer a fine-grid function (typically the
// residual) to the next coarser grid. Coarse boundary values are set to zero.
void restrict_full_weighting(const Grid& fine, Grid& coarse);

// Bilinear prolongation: interpolate a coarse-grid correction to the fine grid
// and ADD it to the fine-grid function (u_fine += P e_coarse).
void prolongate_add(const Grid& coarse, Grid& fine);

}  // namespace poisson::cpu
