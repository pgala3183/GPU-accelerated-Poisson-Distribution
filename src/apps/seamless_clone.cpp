#include "seamless_clone.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "multigrid.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace poisson::clone {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error(msg);
}

double clamp01(double v) {
    return std::max(0.0, std::min(1.0, v));
}

uint8_t to_u8(double v) {
    return static_cast<uint8_t>(std::lround(clamp01(v) * 255.0));
}

double minus_laplacian(const Grid& g, int i, int j) {
    const double idx2 = 1.0 / (g.dx * g.dx);
    const double idy2 = 1.0 / (g.dy * g.dy);
    const double diag = 2.0 * (idx2 + idy2);
    return diag * g(i, j) - idx2 * (g(i - 1, j) + g(i + 1, j)) -
           idy2 * (g(i, j - 1) + g(i, j + 1));
}

}  // namespace

Image load_image(const std::string& path) {
    int w = 0, h = 0, c = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (data == nullptr) {
        fail("failed to load image: " + path + " (" + stbi_failure_reason() +
             ")");
    }
    Image img;
    img.w = w;
    img.h = h;
    img.channels = 3;
    img.pixels.assign(data, data + static_cast<std::size_t>(w) * h * 3);
    stbi_image_free(data);
    return img;
}

void save_image(const std::string& path, const Image& img) {
    if (img.channels != 3) fail("save_image: expected RGB");
    if (!stbi_write_png(path.c_str(), img.w, img.h, 3, img.pixels.data(),
                        img.w * 3)) {
        fail("failed to write image: " + path);
    }
}

int next_mg_size(int n) {
    if (n < 3) return 3;
    int k = 1;
    while (k + 1 < n) k <<= 1;
    return k + 1;
}

Image hard_paste(const Image& target, const Image& source, int sx, int sy,
                 int rw, int rh, int dx, int dy) {
    if (sx < 0 || sy < 0 || sx + rw > source.w || sy + rh > source.h) {
        fail("hard_paste: source rect out of bounds");
    }
    if (dx < 0 || dy < 0 || dx + rw > target.w || dy + rh > target.h) {
        fail("hard_paste: destination rect out of bounds");
    }
    Image out = target;
    for (int j = 0; j < rh; ++j) {
        for (int i = 0; i < rw; ++i) {
            for (int c = 0; c < 3; ++c) {
                out.at(dx + i, dy + j, c) = source.at(sx + i, sy + j, c);
            }
        }
    }
    return out;
}

Image seamless_clone(const Image& target, const Image& source, int sx, int sy,
                     int rw, int rh, int dx, int dy, double tol) {
    // Expand to a geometric-multigrid-compatible size (2^k + 1). Extra rows /
    // columns are taken from the neighbouring target/source pixels so the
    // whole MG domain coincides with the paste rectangle (Dirichlet = target
    // on ∂Ω, unknowns in the interior).
    const int nx = next_mg_size(rw);
    const int ny = next_mg_size(rh);
    if (sx + nx > source.w || sy + ny > source.h) {
        fail("seamless_clone: source cannot cover MG-padded region");
    }
    if (dx + nx > target.w || dy + ny > target.h) {
        fail("seamless_clone: target cannot cover MG-padded region");
    }

    const double spacing_x = 1.0 / (nx - 1);
    const double spacing_y = 1.0 / (ny - 1);

    Image out = target;

    for (int ch = 0; ch < 3; ++ch) {
        Grid g(nx, ny, spacing_x, spacing_y);
        Grid u(nx, ny, spacing_x, spacing_y);
        Grid rhs(nx, ny, spacing_x, spacing_y);

        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                g(i, j) = source.at(sx + i, sy + j, ch) / 255.0;
                u(i, j) = source.at(sx + i, sy + j, ch) / 255.0;
            }
        }

        // Dirichlet ∂Ω: overwrite the domain boundary with the *target*.
        for (int i = 0; i < nx; ++i) {
            u(i, 0) = target.at(dx + i, dy, ch) / 255.0;
            u(i, ny - 1) = target.at(dx + i, dy + ny - 1, ch) / 255.0;
        }
        for (int j = 0; j < ny; ++j) {
            u(0, j) = target.at(dx, dy + j, ch) / 255.0;
            u(nx - 1, j) = target.at(dx + nx - 1, dy + j, ch) / 255.0;
        }

        // Guidance: RHS = A g = -laplacian(g) (source gradient field).
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                rhs(i, j) = minus_laplacian(g, i, j);
            }
        }

        poisson::cpu::Multigrid mg(nx, ny, /*nu_pre=*/2, /*nu_post=*/2);
        const auto result = mg.solve(u, rhs, tol, /*max_cycles=*/200);
        if (!result.converged) {
            fail("seamless_clone: multigrid did not converge on channel " +
                 std::to_string(ch) + " (residual=" +
                 std::to_string(result.residual) + ")");
        }

        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                out.at(dx + i, dy + j, ch) = to_u8(u(i, j));
            }
        }
    }

    return out;
}

Image make_comparison(const Image& before, const Image& after) {
    if (before.w != after.w || before.h != after.h) {
        fail("make_comparison: size mismatch");
    }
    const int gutter = 4;
    Image cmp;
    cmp.w = before.w * 2 + gutter;
    cmp.h = before.h;
    cmp.channels = 3;
    cmp.pixels.assign(static_cast<std::size_t>(cmp.w) * cmp.h * 3, 255);

    for (int j = 0; j < before.h; ++j) {
        for (int i = 0; i < before.w; ++i) {
            for (int c = 0; c < 3; ++c) {
                cmp.at(i, j, c) = before.at(i, j, c);
                cmp.at(before.w + gutter + i, j, c) = after.at(i, j, c);
            }
        }
    }
    return cmp;
}

void write_demo_inputs(const std::string& target_path,
                       const std::string& source_path) {
    // Target: smooth vignette gradient (stands in for a background photo).
    Image target;
    target.w = 640;
    target.h = 480;
    target.channels = 3;
    target.pixels.resize(static_cast<std::size_t>(target.w) * target.h * 3);
    for (int j = 0; j < target.h; ++j) {
        for (int i = 0; i < target.w; ++i) {
            const double uu = i / double(target.w - 1);
            const double vv = j / double(target.h - 1);
            const double vig = 0.82 + 0.18 * std::cos((uu - 0.5) * 3.14159) *
                                         std::cos((vv - 0.5) * 3.14159);
            target.at(i, j, 0) = to_u8((0.18 + 0.50 * vv) * vig);
            target.at(i, j, 1) = to_u8((0.40 + 0.35 * (1.0 - vv)) * vig);
            target.at(i, j, 2) = to_u8((0.62 + 0.28 * (1.0 - uu)) * vig);
        }
    }

    // Source: 257x257 sticker (already MG-sized) — striped circle on gray.
    // Mean colour deliberately mismatches the target so hard-paste seams show.
    Image source;
    source.w = 257;
    source.h = 257;
    source.channels = 3;
    source.pixels.resize(static_cast<std::size_t>(source.w) * source.h * 3);
    const double cx = 0.5 * (source.w - 1);
    const double cy = 0.5 * (source.h - 1);
    const double rad = 0.40 * source.w;
    for (int j = 0; j < source.h; ++j) {
        for (int i = 0; i < source.w; ++i) {
            const double d = std::hypot(i - cx, j - cy);
            if (d > rad) {
                source.at(i, j, 0) = source.at(i, j, 1) = source.at(i, j, 2) =
                    210;
                continue;
            }
            const double stripe =
                (std::sin((i + 0.6 * j) * 0.28) > 0.0) ? 1.0 : 0.50;
            const double edge = clamp01((rad - d) / 8.0);
            source.at(i, j, 0) = to_u8((0.90 * stripe + 0.05) * edge);
            source.at(i, j, 1) = to_u8((0.22 * stripe + 0.05) * edge);
            source.at(i, j, 2) = to_u8((0.12 * stripe + 0.08) * edge);
        }
    }

    save_image(target_path, target);
    save_image(source_path, source);
}

}  // namespace poisson::clone
