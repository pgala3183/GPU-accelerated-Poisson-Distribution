#include "grid.hpp"

#include <cassert>
#include <cmath>

namespace poisson {

Grid::Grid(int nx_, int ny_, double dx_, double dy_)
    : nx(nx_),
      ny(ny_),
      dx(dx_),
      dy(dy_),
      data(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_), 0.0) {}

Grid make_unit_square_grid(int nx, int ny) {
    const double dx = 1.0 / (nx - 1);
    const double dy = 1.0 / (ny - 1);
    return Grid(nx, ny, dx, dy);
}

double interior_rms(const Grid& v) {
    double sum = 0.0;
    for (int j = 1; j < v.ny - 1; ++j) {
        for (int i = 1; i < v.nx - 1; ++i) {
            const double val = v(i, j);
            sum += val * val;
        }
    }
    const int n = (v.nx - 2) * (v.ny - 2);
    return std::sqrt(sum / n);
}

double interior_rms_diff(const Grid& a, const Grid& b) {
    assert(a.nx == b.nx && a.ny == b.ny);
    double sum = 0.0;
    for (int j = 1; j < a.ny - 1; ++j) {
        for (int i = 1; i < a.nx - 1; ++i) {
            const double d = a(i, j) - b(i, j);
            sum += d * d;
        }
    }
    const int n = (a.nx - 2) * (a.ny - 2);
    return std::sqrt(sum / n);
}

const char* version() {
    return "0.2.0";
}

}  // namespace poisson
