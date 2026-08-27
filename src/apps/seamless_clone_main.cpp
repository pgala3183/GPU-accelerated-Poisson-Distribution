#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "seamless_clone.hpp"

namespace {

void usage(const char* argv0) {
    std::printf(
        "Usage:\n"
        "  %s --demo [outdir]\n"
        "      Generate demo target/source, run hard paste + seamless clone,\n"
        "      write before/after comparison PNGs into outdir (default: results).\n"
        "\n"
        "  %s --target T.png --source S.png --out O.png\n"
        "      [--sx SX --sy SY --dx DX --dy DY --size N]\n"
        "      Clone an NxN (or auto MG-padded) patch from S at (SX,SY) onto T\n"
        "      at (DX,DY). Also writes O_before.png (hard paste) and\n"
        "      O_comparison.png (side-by-side).\n",
        argv0, argv0);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            usage(argv[0]);
            return 1;
        }

        const std::string mode = argv[1];

        if (mode == "--demo") {
            const std::string outdir = (argc >= 3) ? argv[2] : "results";
            const std::string target_path = outdir + "/demo_target.png";
            const std::string source_path = outdir + "/demo_source.png";
            const std::string before_path = outdir + "/demo_before.png";
            const std::string after_path = outdir + "/demo_after.png";
            const std::string cmp_path = outdir + "/demo_comparison.png";

            std::printf("Writing demo inputs to %s and %s\n",
                        target_path.c_str(), source_path.c_str());
            poisson::clone::write_demo_inputs(target_path, source_path);

            auto target = poisson::clone::load_image(target_path);
            auto source = poisson::clone::load_image(source_path);

            // Centre the 257x257 sticker on the 640x480 target.
            const int rw = source.w;
            const int rh = source.h;
            const int dx = (target.w - rw) / 2;
            const int dy = (target.h - rh) / 2;

            std::printf("Hard paste at (%d,%d) size %dx%d...\n", dx, dy, rw,
                        rh);
            auto before =
                poisson::clone::hard_paste(target, source, 0, 0, rw, rh, dx, dy);
            poisson::clone::save_image(before_path, before);

            std::printf("Seamless clone (CPU multigrid, RGB)...\n");
            auto after = poisson::clone::seamless_clone(target, source, 0, 0,
                                                        rw, rh, dx, dy);
            poisson::clone::save_image(after_path, after);

            auto cmp = poisson::clone::make_comparison(before, after);
            poisson::clone::save_image(cmp_path, cmp);

            std::printf("Wrote:\n  %s\n  %s\n  %s\n", before_path.c_str(),
                        after_path.c_str(), cmp_path.c_str());
            std::printf(
                "Left = hard paste (visible seam), right = Poisson seamless "
                "clone.\n");
            return 0;
        }

        if (mode == "--target") {
            std::string target_path, source_path, out_path;
            int sx = 0, sy = 0, dx = -1, dy = -1, size = 129;

            for (int i = 1; i < argc; ++i) {
                const std::string a = argv[i];
                auto need = [&](const char* name) -> std::string {
                    if (i + 1 >= argc) {
                        throw std::runtime_error(std::string("missing value for ") +
                                                 name);
                    }
                    return argv[++i];
                };
                if (a == "--target") target_path = need("--target");
                else if (a == "--source") source_path = need("--source");
                else if (a == "--out") out_path = need("--out");
                else if (a == "--sx") sx = std::stoi(need("--sx"));
                else if (a == "--sy") sy = std::stoi(need("--sy"));
                else if (a == "--dx") dx = std::stoi(need("--dx"));
                else if (a == "--dy") dy = std::stoi(need("--dy"));
                else if (a == "--size") size = std::stoi(need("--size"));
                else if (a == "--help") {
                    usage(argv[0]);
                    return 0;
                }
            }
            if (target_path.empty() || source_path.empty() || out_path.empty()) {
                usage(argv[0]);
                return 1;
            }

            auto target = poisson::clone::load_image(target_path);
            auto source = poisson::clone::load_image(source_path);
            const int rw = poisson::clone::next_mg_size(size);
            const int rh = rw;
            if (dx < 0) dx = (target.w - rw) / 2;
            if (dy < 0) dy = (target.h - rh) / 2;

            auto before =
                poisson::clone::hard_paste(target, source, sx, sy, rw, rh, dx, dy);
            auto after = poisson::clone::seamless_clone(target, source, sx, sy,
                                                        rw, rh, dx, dy);
            auto cmp = poisson::clone::make_comparison(before, after);

            const auto dot = out_path.find_last_of('.');
            const std::string stem =
                (dot == std::string::npos) ? out_path : out_path.substr(0, dot);
            poisson::clone::save_image(stem + "_before.png", before);
            poisson::clone::save_image(out_path, after);
            poisson::clone::save_image(stem + "_comparison.png", cmp);
            std::printf("Wrote %s, %s_before.png, %s_comparison.png\n",
                        out_path.c_str(), stem.c_str(), stem.c_str());
            return 0;
        }

        usage(argv[0]);
        return 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
