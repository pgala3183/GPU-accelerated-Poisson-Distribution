#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gauss_seidel.hpp"
#include "grid.hpp"
#include "jacobi_gpu.hpp"
#include "multigrid.hpp"
#include "multigrid_gpu.hpp"
#include "problem.hpp"
#include "rbgs_gpu.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kTol = 1e-8;
constexpr int kRuns = 5;
constexpr int kMaxGsIters = 2'000'000;
constexpr int kMaxMgCycles = 100;

// Nominal sizes the user asked for; actual grids are 2^k+1 for MG nesting.
struct SizeSpec {
    int nominal;  // 64, 128, ...
    int n;        // 65, 129, ...
};

const std::vector<SizeSpec> kSizes = {
    {64, 65},     {128, 129},   {256, 257},  {512, 513},
    {1024, 1025}, {2048, 2049}, {4096, 4097},
};

enum class Method {
    CpuGs,
    CpuMgSerial,
    CpuMgOpenMp,
    GpuJacobi,
    GpuRbgsShared,
    GpuMg,
};

const char* MethodName(Method m) {
    switch (m) {
        case Method::CpuGs:
            return "cpu_gs";
        case Method::CpuMgSerial:
            return "cpu_mg_serial";
        case Method::CpuMgOpenMp:
            return "cpu_mg_omp";
        case Method::GpuJacobi:
            return "gpu_jacobi";
        case Method::GpuRbgsShared:
            return "gpu_rbgs_shared";
        case Method::GpuMg:
            return "gpu_mg";
    }
    return "unknown";
}

// Skip combinations that would take minutes (plain iterative solvers ~O(n^2)
// iterations). Multigrid methods run at every size.
bool ShouldSkip(Method m, int nominal) {
    switch (m) {
        case Method::CpuGs:
            // Single-thread GS is O(n^2) iters; 256 already takes minutes x5.
            return nominal > 128;
        case Method::GpuJacobi:
            // FP64 Jacobi on a consumer GTX 1650 — keep to small grids.
            return nominal > 64;
        case Method::GpuRbgsShared:
            return nominal > 128;
        case Method::CpuMgSerial:
        case Method::CpuMgOpenMp:
        case Method::GpuMg:
            return false;
    }
    return false;
}

void SetOpenMpThreads(int threads) {
#ifdef _OPENMP
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif
}

// Captured once at startup — omp_get_max_threads() shrinks after
// omp_set_num_threads(1), so we must not re-query it for the OpenMP case.
int g_hw_threads = 1;

int MaxOpenMpThreads() { return g_hw_threads; }

double ElapsedMs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double Median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t mid = v.size() / 2;
    if (v.size() % 2 == 1) return v[mid];
    return 0.5 * (v[mid - 1] + v[mid]);
}

int MedianInt(std::vector<int> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct RunResult {
    double wall_ms = 0.0;
    int iters_or_cycles = 0;
    bool converged = false;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double compute_ms = 0.0;
};

RunResult RunOnce(Method method, int n) {
    RunResult out;
    const poisson::Grid f = poisson::make_source_grid(n, n);
    poisson::Grid u = poisson::make_unit_square_grid(n, n);

    const auto t0 = Clock::now();

    switch (method) {
        case Method::CpuGs: {
            const auto r = poisson::cpu::gauss_seidel(u, f, kTol, kMaxGsIters);
            out.iters_or_cycles = r.iterations;
            out.converged = r.converged;
            out.compute_ms = ElapsedMs(t0, Clock::now());
            break;
        }
        case Method::CpuMgSerial:
        case Method::CpuMgOpenMp: {
            poisson::cpu::Multigrid mg(n, n, 2, 2);
            const auto r = mg.solve(u, f, kTol, kMaxMgCycles);
            out.iters_or_cycles = r.cycles;
            out.converged = r.converged;
            out.compute_ms = ElapsedMs(t0, Clock::now());
            break;
        }
        case Method::GpuJacobi: {
            poisson::gpu::GpuTransferTiming timing;
            const auto r =
                poisson::gpu::jacobi(u, f, kTol, kMaxGsIters, 25, &timing);
            out.iters_or_cycles = r.iterations;
            out.converged = r.converged;
            out.h2d_ms = timing.h2d_ms;
            out.d2h_ms = timing.d2h_ms;
            out.compute_ms = timing.compute_ms;
            break;
        }
        case Method::GpuRbgsShared: {
            poisson::gpu::GpuTransferTiming timing;
            const auto r = poisson::gpu::rbgs(
                u, f, kTol, kMaxGsIters, 25,
                poisson::gpu::RbgsVariant::SharedMemory, &timing);
            out.iters_or_cycles = r.iterations;
            out.converged = r.converged;
            out.h2d_ms = timing.h2d_ms;
            out.d2h_ms = timing.d2h_ms;
            out.compute_ms = timing.compute_ms;
            break;
        }
        case Method::GpuMg: {
            poisson::gpu::GpuTransferTiming timing;
            poisson::gpu::MultigridGpu mg(n, n, 2, 2);
            const auto r = mg.solve(u, f, kTol, kMaxMgCycles, &timing);
            out.iters_or_cycles = r.cycles;
            out.converged = r.converged;
            out.h2d_ms = timing.h2d_ms;
            out.d2h_ms = timing.d2h_ms;
            out.compute_ms = timing.compute_ms;
            break;
        }
    }

    out.wall_ms = ElapsedMs(t0, Clock::now());
    // For CPU methods, wall == compute; for GPU, prefer explicit breakdown sum
    // when available so wall reflects total including transfers.
    if (method == Method::GpuJacobi || method == Method::GpuRbgsShared ||
        method == Method::GpuMg) {
        out.wall_ms = out.h2d_ms + out.compute_ms + out.d2h_ms;
    }
    return out;
}

struct MedianRow {
    Method method;
    int nominal = 0;
    int n = 0;
    double wall_ms = 0.0;
    int iters = 0;
    double ms_per_iter = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double compute_ms = 0.0;
    bool converged = false;
};

MedianRow BenchmarkConfig(Method method, const SizeSpec& size) {
    MedianRow row;
    row.method = method;
    row.nominal = size.nominal;
    row.n = size.n;

    if (ShouldSkip(method, size.nominal)) {
        std::printf("  SKIP  %-16s n=%4d (too slow for this method)\n",
                    MethodName(method), size.nominal);
        row.converged = false;
        return row;
    }

    // Thread policy for this method.
    if (method == Method::CpuGs || method == Method::CpuMgSerial) {
        SetOpenMpThreads(1);
    } else if (method == Method::CpuMgOpenMp) {
        SetOpenMpThreads(MaxOpenMpThreads());
    }

    // Warm-up (untimed) — CUDA JIT / page faults / OpenMP pool.
    (void)RunOnce(method, size.n);

    std::vector<double> walls, h2ds, d2hs, computes;
    std::vector<int> iters;
    bool all_ok = true;

    for (int r = 0; r < kRuns; ++r) {
        const RunResult once = RunOnce(method, size.n);
        walls.push_back(once.wall_ms);
        h2ds.push_back(once.h2d_ms);
        d2hs.push_back(once.d2h_ms);
        computes.push_back(once.compute_ms);
        iters.push_back(once.iters_or_cycles);
        all_ok = all_ok && once.converged;
    }

    row.wall_ms = Median(walls);
    row.h2d_ms = Median(h2ds);
    row.d2h_ms = Median(d2hs);
    row.compute_ms = Median(computes);
    row.iters = MedianInt(iters);
    row.ms_per_iter =
        (row.iters > 0) ? (row.wall_ms / static_cast<double>(row.iters)) : 0.0;
    row.converged = all_ok;

    std::printf(
        "  OK    %-16s n=%4d  wall=%8.2f ms  iters/cycles=%7d  "
        "h2d=%6.2f  d2h=%6.2f  compute=%8.2f ms\n",
        MethodName(method), size.nominal, row.wall_ms, row.iters, row.h2d_ms,
        row.d2h_ms, row.compute_ms);
    return row;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_path = "results/benchmark.csv";
    if (argc > 1) {
        out_path = argv[1];
    }

#ifdef _OPENMP
    g_hw_threads = omp_get_max_threads();
#endif

    std::printf("Poisson solver benchmark\n");
    std::printf("  tolerance = %.0e, runs/config = %d (median reported)\n",
                kTol, kRuns);
#ifdef _OPENMP
    std::printf("  OpenMP max threads = %d\n", MaxOpenMpThreads());
#else
    std::printf("  OpenMP not available — CPU 'omp' method runs single-threaded\n");
#endif
    std::printf("  output = %s\n\n", out_path.c_str());

    const std::vector<Method> methods = {
        Method::CpuGs,         Method::CpuMgSerial, Method::CpuMgOpenMp,
        Method::GpuJacobi,     Method::GpuRbgsShared, Method::GpuMg,
    };

    std::vector<MedianRow> rows;
    for (const SizeSpec& size : kSizes) {
        std::printf("--- nominal grid %d x %d (actual %d x %d) ---\n",
                    size.nominal, size.nominal, size.n, size.n);
        for (Method m : methods) {
            rows.push_back(BenchmarkConfig(m, size));
        }
        std::printf("\n");
    }

    std::ofstream csv(out_path);
    if (!csv) {
        std::fprintf(stderr, "failed to open %s for writing\n",
                     out_path.c_str());
        return 1;
    }

    csv << "method,grid_nominal,grid_n,wall_ms_median,iters_or_cycles_median,"
           "ms_per_iter_median,h2d_ms_median,d2h_ms_median,compute_ms_median,"
           "tol,runs,converged,skipped\n";

    for (const MedianRow& row : rows) {
        const bool skipped = ShouldSkip(row.method, row.nominal);
        csv << MethodName(row.method) << ',' << row.nominal << ',' << row.n
            << ',' << row.wall_ms << ',' << row.iters << ',' << row.ms_per_iter
            << ',' << row.h2d_ms << ',' << row.d2h_ms << ',' << row.compute_ms
            << ',' << kTol << ',' << kRuns << ',' << (row.converged ? 1 : 0)
            << ',' << (skipped ? 1 : 0) << '\n';
    }

    std::printf("Wrote %s (%zu rows)\n", out_path.c_str(), rows.size());
    return 0;
}
