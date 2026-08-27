#pragma once

// Poisson seamless cloning (Pérez, Gangnet, Blake — SIGGRAPH 2003).
//
// In the clone region Ω we solve
//     -laplacian(f) = -laplacian(g)     (= div(∇g) with our sign convention)
// with Dirichlet data f|∂Ω taken from the *target* image. The guidance field
// is the source gradient ∇g, so texture from the source is preserved while
// the colour offset matches the target around the boundary.

#include <cstdint>
#include <string>
#include <vector>

#include "grid.hpp"

namespace poisson::clone {

struct Image {
    int w = 0;
    int h = 0;
    int channels = 0;              // 3 = RGB
    std::vector<uint8_t> pixels;   // row-major, RGBRGB...

    uint8_t& at(int x, int y, int c) {
        return pixels[(static_cast<std::size_t>(y) * w + x) * channels + c];
    }
    uint8_t at(int x, int y, int c) const {
        return pixels[(static_cast<std::size_t>(y) * w + x) * channels + c];
    }
};

Image load_image(const std::string& path);
void save_image(const std::string& path, const Image& img);

// Smallest 2^k + 1 that is >= n (required by the geometric multigrid hierarchy).
int next_mg_size(int n);

// Hard-paste source[sx:sx+rw, sy:sy+rh] onto target at (dx, dy). Used for the
// "before" comparison image.
Image hard_paste(const Image& target, const Image& source, int sx, int sy,
                 int rw, int rh, int dx, int dy);

// Seamless clone of the same rectangle using CPU multigrid. Returns the full
// target-sized composite. Solves each RGB channel independently.
//
// The rectangular region is padded to an MG-compatible size; padded pixels
// outside the true paste area keep the target values (they act as extra
// Dirichlet "halo" and do not change the visible result).
Image seamless_clone(const Image& target, const Image& source, int sx, int sy,
                     int rw, int rh, int dx, int dy, double tol = 1e-6);

// Side-by-side RGB image: [hard paste | seamless], with a 1px white gutter.
Image make_comparison(const Image& before, const Image& after);

// Synthesize a simple demo pair (gradient target + patterned source blob).
void write_demo_inputs(const std::string& target_path,
                       const std::string& source_path);

}  // namespace poisson::clone
