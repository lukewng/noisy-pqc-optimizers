# shot-adaptive imfil

training quantum circuits means optimizing a loss you can only estimate from a finite number of measurement shots.
Implicit Filtering (ImFil) is a derivative-free optimizer built for noisy objectives, but its convergence proof needs
the noise to shrink faster than its step size h. with a fixed shot count it never does, so ImFil ends up fitting
noise. this repo makes the shot count grow as h shrinks, N(h) = ⌈(σ̂/τh)²(h₀/h)^δ⌉, which restores the condition
([proof](docs/theory.md)), and benchmarks the result against CMA-ES, SPSA, COBYLA and gCANS on equal shot budgets.

why it matters: shots are the real cost on quantum hardware. the result is that adaptive shots fix ImFil's failure
mode, but ImFil still loses to CMA-ES, SPSA and gCANS. its stencil burns too many evaluations per step.

> rebuilt in 2026 from my 2024 A\*STAR IHPC internship project. original code wasn't kept.

## figures

![](figures/noise_to_scale.png)

noise relative to step size (|φ|/h) as ImFil refines. with fixed shots it doubles every step, reaching ~5× the step at
100 shots. with adaptive shots it falls to ~0.1 and stays there.

![](figures/shot_schedule.png)

shots per circuit chosen by the schedule: 10 at the coarsest step, ~50,000 at the finest.

![](figures/learning_curves.png)

exact training loss vs total shots spent, median of 10 seeds, on Iris (2 qubits), Wine (4) and breast cancer (5).
SA-ImFil tracks the best fixed-shot ImFil without having to pick a shot count. CMA-ES, SPSA and gCANS finish lower.

## numbers

final exact training loss, mean of 10 seeds, 2×10⁶ shots per training sample:

| | Iris | Wine | Cancer |
|---|---|---|---|
| SA-ImFil | 1.032 | 0.998 | 0.537 |
| ImFil, 100 shots | 1.029 | 0.993 | 0.535 |
| ImFil, 10k shots | 1.141 | 1.385 | 0.692 |
| gCANS | 1.012 | 0.942 | 0.516 |
| CMA-ES, 1k | 1.014 | 0.932 | 0.508 |
| SPSA, 100 | 1.019 | 0.931 | 0.509 |
| COBYLA, 1k | 1.091 | 1.115 | 0.577 |

all methods, test accuracy and significance tests in [results/summary.md](results/summary.md). also found a bug in
scikit-quant's ImFil that disables the feature this relies on: [docs/upstream_bug.md](docs/upstream_bug.md).

small problems (12–26 parameters), simulated shot noise only. the first SA-ImFil run had a bug, fixed and rerun
without retuning (old run in `results/main_v0.csv`).

## run

```bash
pip install -r requirements.txt
python -m pytest tests -q
python experiments/run.py main --seeds 10
python experiments/analyze.py
```

MIT
