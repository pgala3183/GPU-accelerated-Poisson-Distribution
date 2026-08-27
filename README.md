# GPU-Accelerated Poisson Solver

This project solves the 2D Poisson equation with geometric multigrid, comparing
optimized CPU (OpenMP) and CUDA GPU implementations on the same manufactured
problem and the same V-cycle structure. The goal is a clean, interview-ready
codebase that shows why multigrid beats plain iterative methods asymptotically,
how a red-black Gauss–Seidel smoother maps onto a GPU, and what real speedups
look like on consumer hardware (NVIDIA GTX 1650).

## Mathematical background

### The PDE

We solve the Dirichlet problem on the unit square \(\Omega = (0,1)^2\):

\[
-\nabla^2 u = f \quad \text{in } \Omega, \qquad u = 0 \quad \text{on } \partial\Omega.
\]

The Laplacian is discretized with the standard second-order five-point stencil
on a uniform grid with spacing \(h\). With \(n\) points per axis including
boundaries (\(h = 1/(n-1)\)), the interior unknowns form a sparse SPD system
\(A\mathbf{u} = \mathbf{f}\).

### Manufactured solution

Verification uses

\[
u_{\mathrm{exact}}(x,y) = \sin(\pi x)\sin(\pi y),
\qquad
f(x,y) = 2\pi^2\sin(\pi x)\sin(\pi y),
\]

which satisfies homogeneous Dirichlet conditions. Refining \(h \to h/2\) and
observing that \(\|u_h - u_{\mathrm{exact}}\|_2\) drops by about \(4\times\)
confirms second-order accuracy \(O(h^2)\).

### Why multigrid beats Jacobi / Gauss–Seidel

Plain stationary iterations damp **high-frequency** error quickly but crawl on
**smooth** (low-frequency) error — the iteration count grows like \(O(1/h^2)\).
A multigrid V-cycle:

1. **Pre-smooth** on the fine grid (kill oscillatory error),
2. **Restrict** the residual to a coarser grid (smooth error looks oscillatory
   there),
3. **Solve / recurse** cheaply on the coarse problem,
4. **Prolongate** the correction back and **post-smooth**.

The result is a convergence factor roughly independent of \(h\) (here \(\approx 0.065\)
per V-cycle), so a handful of cycles reach a fixed tolerance at every grid size.

## Architecture

```
project/
├── CMakeLists.txt
├── src/
│   ├── common/          # Grid, manufactured problem, I/O helpers (backend-agnostic)
│   ├── cpu/             # Jacobi, red-black GS, geometric multigrid (OpenMP)
│   ├── gpu/             # CudaGrid, Jacobi, RBGS (± shared mem), MultigridGpu
│   └── apps/            # Seamless-cloning demo (stb_image + CPU multigrid)
├── tests/               # GoogleTest: accuracy, MG vs GS, GPU↔CPU agreement
├── benchmark/           # Cross-method timing harness → CSV
├── scripts/             # plot_results.py (matplotlib)
├── docs/                # Committed plots + demo images for the README
├── results/             # Local CSV / logs (gitignored except tracked docs copies)
└── third_party/stb/     # stb_image / stb_image_write
```

Build targets: `cpu_solver`, `gpu_solver`, `benchmark`, `tests`, `seamless_clone`.

## Build and run

### Dependencies

| Dependency | Notes |
|------------|--------|
| **CMake** ≥ 3.18 | |
| **C++17** compiler | MSVC 2022 Build Tools used in development |
| **CUDA Toolkit** | Developed/tested with **CUDA 13.3**, arch **`sm_75`** (GTX 1650) |
| **OpenMP** | Used by CPU solvers; MSVC `/openmp` |
| **Git** | GoogleTest via CMake `FetchContent` |
| **Python 3** + `matplotlib`, `pandas` | Optional, for plotting (`requirements.txt`) |

Override the CUDA architecture if needed:

```bat
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
```

### Configure and build (Windows / VS Build Tools)

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Binaries land in `build/bin/`.

### Tests

```bat
build\bin\tests.exe
```

### Benchmark (median of 5 runs → CSV)

```bat
build\bin\benchmark.exe results\benchmark.csv
python -m pip install -r requirements.txt
python scripts\plot_results.py results\benchmark.csv
```

### Seamless-cloning demo

```bat
build\bin\seamless_clone.exe --demo results
```

## Results

Hardware for the numbers below: **NVIDIA GeForce GTX 1650**, **8 OpenMP threads**
on an Intel i5-11300H, tolerance \(10^{-8}\), median of 5 runs. Geometric
multigrid uses grids with \(n = 2^k+1\) points (reported as nominal \(2^k\)).

### Wall-clock vs grid size

![Wall-clock time vs grid size](docs/wallclock_vs_n.png)

### Speedup bar chart

![GPU multigrid speedups](docs/speedup_bars.png)

### Key speedup numbers

1. **Hardware speedup (GPU multigrid vs multi-threaded CPU multigrid)**  
   At nominal **4096²**:
   - CPU MG (OpenMP, 8 threads): **1598 ms** wall
   - GPU MG: **1148 ms** wall (**1.39×** faster)  
   - Compute-only (excluding H2D/D2H): **1572 ms → 955 ms** (**1.65×**)

2. **Algorithmic speedup (GPU multigrid vs GPU naive Jacobi)**  
   At nominal **64²** (largest size where full Jacobi convergence was timed):
   - GPU Jacobi: **184 ms**, **17,200** iterations
   - GPU MG: **10.8 ms**, **8** V-cycles  
   - **~17×** wall-clock speedup; iteration count drops by **~2000×**  
   At larger \(n\), plain Jacobi is skipped in the harness because iteration
   count scales like \(O(1/h^2)\) and becomes impractical — which is exactly
   the algorithmic point multigrid is making.

Both CPU and GPU multigrid need **8 V-cycles** with convergence factor
**≈ 0.065** from \(n=65\) through \(n=4097\).

## Key optimizations

Profiler-driven Nsight passes are recorded in
[`results/optimization_log.md`](results/optimization_log.md). Lessons already
measured in this codebase:

| Experiment | Before → after | Takeaway |
|------------|----------------|----------|
| **Shared-memory RBGS tiling** vs naive global-memory RBGS (n=1024) | **0.312 → 0.336 ms/iter** (**7.5% slower**) | On consumer Turing FP64, halo load + `__syncthreads` can outweigh reuse for a 5-point stencil. Measure; don’t assume shared memory wins. |
| **OpenMP on CPU multigrid** (n=4096) | serial **2494 ms → 1598 ms** (**~1.6×**) | Good but memory-bound; hyperthreads add little past physical cores. |
| **Residual check every 25 iters** (Jacobi / RBGS) | vs every iteration | Avoids a full-grid reduction or D2H each step; documented tradeoff in GPU drivers. |
| **On-device MG transfers** | restrict / prolongate as CUDA kernels | No PCIe between levels; host sync only for residual checks and final D2H. |
| **Strided red-black indexing** | vs early-exit half-idle warps | Threads map only to the active colour for the naive RBGS kernel. |

## Visualization / demo — seamless cloning

Poisson image editing (Pérez–Gangnet–Blake): paste a source patch into a target
image by solving \(A\mathbf{f} = A\mathbf{g}\) in the region with Dirichlet data
from the target. The existing multigrid core is reused; only the problem setup
is new (`src/apps/`, `stb_image`).

**Left:** hard paste (visible seam). **Right:** seamless Poisson clone.

![Seamless clone before / after](docs/demo_comparison.png)

```bat
build\bin\seamless_clone.exe --demo results
```

## Future work

- **3D Poisson** with a 7-point stencil and 3D restriction/prolongation
- **Multi-GPU domain decomposition** (halo exchange between subdomains)
- **W-cycles / full multigrid (FMG)** for better asymptotic constants
- **Mixed precision** (FP32 smoother, FP64 residual) on consumer GPUs where
  FP64 throughput is limited
- **Nsight Compute–guided kernel tuning** (occupancy, `__ldg`, tile size) —
  see the optimization log
- **CUDA–OpenGL interop** live heatmap of the solution each V-cycle

## License

This project is released under the [MIT License](LICENSE).
