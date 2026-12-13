# Learning how heat moves: measured experiments

These results come from completed GD and SGD trials. Historical runs outside this directory are not included or relabeled.

| Trial | Method | Updates | Full final loss | Relative field error | Estimated α | Relative α error | Training (s) | Convergence update |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [demonstration](demonstration/report.json) | GD | 6,000 | 0.0019968 | 2.55% | 0.093910 | 6.09% | 72.57 | not reached |
| [reconstruction-gd](reconstruction-gd/report.json) | GD | 12,000 | 0.0015079 | 2.26% | 0.095989 | 4.01% | 140.82 | 11600 |
| [reconstruction-sgd](reconstruction-sgd/report.json) | SGD | 12,000 | 0.0010301 | 1.49% | 0.095974 | 4.03% | 132.62 | not reached |
| [sgd-demonstration](sgd-demonstration/report.json) | SGD | 6,000 | 0.0032125 | 7.92% | 0.093870 | 6.13% | 64.55 | not reached |

## What these runs establish

The study asks whether physical constraints and sparse noisy measurements can jointly recover a temperature field and thermal diffusivity. GD/SGD comparisons support that investigation; they are not the central scientific question.

A missing convergence update means the specified full-loss criterion was not reached within the budget. We still report the measured outcome. A small training loss is not itself a guarantee of an accurate diffusivity estimate.

### demonstration

Noise σ=0.01; 50 measurements; 250 equation points; true α=0.1; starting α=0.5; learning rate=0.02; seed=42; SGD batch/category=32; criterion=0.001 for 3 consecutive checks, every 100 updates.

Points processed: 2,424,400 (training plus diagnostics). Reference field labels and true α were not supplied to inverse training.

### reconstruction-gd

Noise σ=0.01; 50 measurements; 250 equation points; true α=0.1; starting α=0.5; learning rate=0.01; seed=42; SGD batch/category=32; criterion=0.001 for 3 consecutive checks, every 200 updates.

Points processed: 4,824,400 (training plus diagnostics). Reference field labels and true α were not supplied to inverse training.

### reconstruction-sgd

Noise σ=0.01; 50 measurements; 250 equation points; true α=0.1; starting α=0.5; learning rate=0.01; seed=42; SGD batch/category=32; criterion=0.001 for 3 consecutive checks, every 200 updates.

Points processed: 1,560,400 (training plus diagnostics). Reference field labels and true α were not supplied to inverse training.

### sgd-demonstration

Noise σ=0.01; 50 measurements; 250 equation points; true α=0.1; starting α=0.5; learning rate=0.02; seed=42; SGD batch/category=32; criterion=0.001 for 3 consecutive checks, every 100 updates.

Points processed: 792,400 (training plus diagnostics). Reference field labels and true α were not supplied to inverse training.

## Reproduction

```bash
python -m src.train --config configs/reconstruction.json --strategy gd --output results/research/reconstruction-gd
python -m src.train --config configs/reconstruction.json --strategy sgd --output results/research/reconstruction-sgd
streamlit run app.py
```

The reconstruction configuration checks losses every 200 updates. Runtime varies with software versions and other activity. The paper also accepts explicit reader-run experiments and stores their full settings beside each result.
