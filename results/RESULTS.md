# Measured results

This report is generated from completed training artifacts. No values are fabricated.

## Longer inverse demonstration

CPU: **12th Gen Intel(R) Core(TM) i7-1255U**, 12 logical cores; Windows-10-10.0.26300-SP0; Python 3.11.0; PyTorch 2.8.0+cpu; float32; 1 training thread(s).

Configuration: true α=0.1, initial α=0.5, 100 observations, σ=0.01, 1000 collocation, 100 boundary and 100 initial points; seed 42; 2000 Adam and at most 500 L-BFGS iterations.

| Method | Field relative L2 (%) | Estimated α | Relative α error (%) | Runtime (s) |
| --- | ---: | ---: | ---: | ---: |
| Inverse PINN | 0.31120 | 0.099229 | 0.7712 | 60.20229 |
| Analytical least squares | 0.28223 | 0.099341 | 0.6587 | 0.00660 |
| Finite differences, known α | 0.00703 | known | — | 0.02822 |

PINN RMSE=0.0014484; maximum absolute error=0.0044881; unseen PDE residual MSE=3.169e-06; boundary MSE=1.728e-06; initial MSE=9.833e-07. Warmed-up 10,201-point inference: 13.493 ms. 2400 optimizer steps, 2834 backward objective evaluations.

Finite differences know true α. Least squares knows the closed-form expression. Both conventional methods outperform this PINN in field accuracy and measured runtime.

## Scientific suite

Suite mode: quick; seeds: 42, 43. The saved suite uses matched configurations; point counts, threads and optimizer budgets are recorded in the raw trials. Values below are mean ± sample standard deviation across completed seeds. These are fixed-budget comparisons; two trials give limited statistical evidence. Runtime includes logging and startup overhead, which is larger for the first training run of a process.

### Optimizer comparison

| strategy | Trials | Field relative L2 (%) | Relative α error (%) | Training (s) | Objective evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| adam | 2 | 39.956 ± 0.629 | 241.942 ± 0.778 | 9.412 ± 3.202 | 500.0 ± 0.0 |
| hybrid | 2 | 0.990 ± 0.079 | 0.990 ± 0.445 | 9.922 ± 0.267 | 703.5 ± 0.7 |
| lbfgs | 2 | 1.159 ± 0.063 | 1.343 ± 1.053 | 3.284 ± 0.453 | 207.0 ± 2.8 |

[Raw completed trials](optimizer_comparison.csv); [seed summaries](optimizer_comparison_summary.csv).

### Measurement noise

| noise | Trials | Field relative L2 (%) | Relative α error (%) | Training (s) | Objective evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 2 | 0.945 ± 0.105 | 0.859 ± 0.572 | 9.717 ± 0.034 | 703.0 ± 0.0 |
| 0.01 | 2 | 0.990 ± 0.079 | 0.990 ± 0.445 | 9.922 ± 0.267 | 703.5 ± 0.7 |
| 0.05 | 2 | 1.986 ± 0.364 | 3.639 ± 0.013 | 9.959 ± 0.343 | 702.5 ± 0.7 |
| 0.1 | 2 | 3.384 ± 1.205 | 6.595 ± 1.266 | 9.908 ± 0.098 | 705.0 ± 2.8 |

| Noise σ | Least-squares relative α error (%) |
| --- | ---: |
| 0.0 | 0.000 ± 0.000 |
| 0.01 | 0.753 ± 0.415 |
| 0.05 | 3.790 ± 2.150 |
| 0.1 | 7.647 ± 4.491 |

[Raw completed trials](noise_sensitivity.csv); [seed summaries](noise_sensitivity_summary.csv).

### Observation count

| observations | Trials | Field relative L2 (%) | Relative α error (%) | Training (s) | Objective evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 2 | 0.995 ± 0.048 | 1.119 ± 1.208 | 9.711 ± 0.127 | 705.0 ± 2.8 |
| 25 | 2 | 1.157 ± 0.339 | 1.466 ± 0.228 | 10.004 ± 0.336 | 703.0 ± 1.4 |
| 50 | 2 | 0.990 ± 0.079 | 0.990 ± 0.445 | 9.922 ± 0.267 | 703.5 ± 0.7 |
| 100 | 2 | 1.038 ± 0.145 | 1.606 ± 0.027 | 9.939 ± 0.189 | 703.5 ± 0.7 |

[Raw completed trials](data_efficiency.csv); [seed summaries](data_efficiency_summary.csv).

### True diffusivity

| true_alpha | Trials | Field relative L2 (%) | Relative α error (%) | Training (s) | Objective evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 2 | 0.439 ± 0.167 | 0.551 ± 0.250 | 9.755 ± 0.021 | 703.0 ± 0.0 |
| 0.1 | 2 | 0.990 ± 0.079 | 0.990 ± 0.445 | 9.922 ± 0.267 | 703.5 ± 0.7 |
| 0.2 | 2 | 2.169 ± 0.458 | 0.777 ± 0.715 | 9.829 ± 0.048 | 707.0 ± 1.4 |

[Raw completed trials](diffusivity_recovery.csv); [seed summaries](diffusivity_recovery_summary.csv).

### Physics versus supervised learning

| problem | Trials | Field relative L2 (%) | Relative α error (%) | Training (s) | Objective evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| inverse | 2 | 0.990 ± 0.079 | 0.990 ± 0.445 | 9.922 ± 0.267 | 703.5 ± 0.7 |
| supervised | 2 | 1.146 ± 0.041 | — | 2.222 ± 1.699 | 712.0 ± 5.7 |

[Raw completed trials](supervised_comparison.csv); [seed summaries](supervised_comparison_summary.csv).

**24 unique training configurations** were completed and reused across the studies.

Adam alone is deliberately reported at the short quick budget, even when poorly converged. More observations do not guarantee monotonically lower error at a fixed optimizer budget. The supervised control has no physical estimation procedure, so its α error is omitted.

## CPU scaling

10 warm-up updates, followed by 100 timed Adam updates per repeat, 3 sequential repeats. One-factor-at-a-time sweeps; float32, depth three. Timing includes objective, backward, update and history recording. Speedup is defined only against the matching one-thread baseline.

| Threads | Collocation | Width | Iteration (ms, mean ± SD) | Iterations/s | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100 | 32 | 12.470 ± 0.097 | 80.20 | — |
| 1 | 250 | 32 | 13.513 ± 0.044 | 74.00 | — |
| 1 | 500 | 32 | 15.382 ± 0.092 | 65.01 | — |
| 1 | 1000 | 16 | 14.360 ± 0.131 | 69.64 | — |
| 1 | 1000 | 32 | 18.840 ± 0.116 | 53.08 | 1.000× |
| 1 | 1000 | 64 | 32.327 ± 0.236 | 30.93 | — |
| 1 | 2000 | 32 | 25.967 ± 0.109 | 38.51 | — |
| 2 | 1000 | 32 | 36.229 ± 1.819 | 27.65 | 0.520× |
| 4 | 1000 | 32 | 51.490 ± 5.641 | 19.58 | 0.366× |
| 8 | 1000 | 32 | 82.691 ± 23.404 | 12.91 | 0.228× |

The fastest measured thread count for the default workload was 1. One thread was used for saved training trials based on the initial benchmark. More collocation points and larger widths increase per-step work. These short benchmarks do not measure converged solution accuracy. See [metadata](cpu_benchmark/metadata.json) and [raw repeats](cpu_benchmark/trials.csv).

## Saved forward demonstration

The known-diffusivity forward model trained in 12.64 s with field relative L2 error 0.4856% and RMSE 0.002260. It uses only PDE, initial and boundary losses, with observation loss disabled. Its complete configuration and errors are in [the forward report](forward/report.json).

## Validation and execution scope

Local validation: **24 tests passed, 0 failed**; Ruff: passed. Dashboard tab rendering and slider changes are included in the tests. GitHub Actions results are separate from these local outcomes.

Completed: the longer default inverse demonstration; quick two-seed optimizer, noise, data-efficiency, diffusivity-recovery and supervised studies; CPU thread/collocation/width benchmarks. Full-budget multi-seed sensitivity sweeps have **not** been run. No real sensor data or arbitrary-diffusivity generalization is claimed.

## Reproduction

```bash
python -m src.train --config configs/default.json --threads 1 --output results/default
python -m experiments.run_all --mode quick --threads 1 --seeds 42 43
python -m experiments.export_figures
python -m pytest -q
python -m ruff check .
python -m experiments.summarize_results
streamlit run app.py
```

Trial caching avoids redundant training; use `--force` with experiment commands to rerun. Different CPUs, package versions and desktop load can change timings and numerical trajectories.
