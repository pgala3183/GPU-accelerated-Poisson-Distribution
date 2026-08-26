#include "problem.hpp"

#include <cmath>

namespace poisson {
namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

double exact_solution(double x, double y) {
    return std::sin(kPi * x) * std::sin(kPi * y);
}

double source_term(double x, double y) {
    return 2.0 * kPi * kPi * std::sin(kPi * x) * std::sin(kPi * y);
}

Grid make_source_grid(int nx, int ny) {
    Grid f = make_unit_square_grid(nx, ny);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            f(i, j) = source_term(f.x(i), f.y(j));
        }
    }
    return f;
}

Grid make_exact_grid(int nx, int ny) {
    Grid u = make_unit_square_grid(nx, ny);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            u(i, j) = exact_solution(u.x(i), u.y(j));
        }
    }
    return u;
}

}  // namespace poisson
