# GPU Multigrid Optimization Log

Target: GPU multigrid V-cycle (RBGS smoother + transfers) on GTX 1650 (sm_75).
Benchmark: `build/bin/benchmark.exe` — focus on `gpu_mg` wall / compute times.
Profilers: `nsys profile`, `ncu` (Nsight Compute).

## Baseline (pre-Nsight)

| Metric | Value | Source |
|--------|------:|--------|
| GPU | NVIDIA GeForce GTX 1650 (sm_75) | device query |
| Peak DRAM bandwidth (theoretical) | ~192 GB/s (GDDR6, 128-bit @ 12 Gbps) | datasheet |
| Peak FP64 | ~1/32 of FP32 on consumer Turing | architecture |
| gpu_mg wall @ 1024 (median) | 93.90 ms | benchmark.csv |
| gpu_mg compute @ 1024 | 81.01 ms | benchmark.csv |
| gpu_mg wall @ 2048 | 297.11 ms | benchmark.csv |
| gpu_mg compute @ 2048 | 249.97 ms | benchmark.csv |
| gpu_mg wall @ 4096 | 1148.13 ms | benchmark.csv |
| gpu_mg compute @ 4096 | 955.21 ms | benchmark.csv |

Profiler kernel table (fill after first `nsys` / `ncu` paste):

| Kernel | Duration | DRAM BW achieved | % of peak | Occupancy | Top stall | Notes |
|--------|---------:|-----------------:|----------:|----------:|-----------|-------|
| _(pending)_ | | | | | | |

---

## Change log

### 2026-08-26 — Shared-memory RBGS tiling vs naive (pre-Nsight)

**Hypothesis:** Loading a tile + halo into shared memory should cut DRAM traffic
for the 5-point stencil and reduce ms/iteration.

**Change:** `rbgs_shared_colour_kernel` / tiled launch (`TILE=16`) vs strided
global-memory naive RBGS (`src/gpu/rbgs_kernel.cu`).

**Benchmark before → after (n=1024, CUDA events, ms/iteration):**

| Variant | ms / iteration |
|---------|---------------:|
| Naive (global) | 0.312 |
| Shared (tiled + halo) | 0.336 |
| Δ | **+0.024 ms (7.5% slower)** |

**Verdict:** Regressed on this GPU. Halo loads + `__syncthreads` outweighed
reuse for FP64 5-point RBGS on consumer Turing. **Keep naive as default
smoother for MultigridGpu;** shared path retained for A/B testing.

**Keep?** No (as default). Revisit after Nsight confirms bandwidth headroom.

### 2026-08-26 — OpenMP CPU multigrid thread scaling

**Hypothesis:** Red-black GS + OpenMP on transfers should speed up CPU MG.

**Benchmark (median wall ms, tol=1e-8):**

| Grid | 1 thread | 8 threads | Speedup |
|------|--------:|----------:|--------:|
| 1024 | 153.1 | 85.5 | 1.79× |
| 2048 | 644.5 | 391.1 | 1.65× |
| 4096 | 2493.5 | 1598.0 | 1.56× |

**Verdict:** Helped; saturates around physical core count (memory-bound).

**Keep?** Yes.

---

_(Further Nsight-driven entries go below.)_
