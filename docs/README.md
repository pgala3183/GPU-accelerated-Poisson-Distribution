# Docs assets

Images referenced by the root [README](../README.md):

| File | Description |
|------|-------------|
| `wallclock_vs_n.png` | Log-log wall-clock vs grid size (all methods) |
| `speedup_bars.png` | GPU MG speedup vs CPU MG OpenMP and GPU Jacobi |
| `demo_comparison.png` | Seamless clone before (left) / after (right) |
| `demo_before.png` | Hard-paste only |
| `demo_after.png` | Poisson seamless clone only |

Regenerate plots from a local benchmark CSV:

```bat
build\bin\benchmark.exe results\benchmark.csv
python scripts\plot_results.py results\benchmark.csv
copy results\wallclock_vs_n.png docs\
copy results\speedup_bars.png docs\
```
