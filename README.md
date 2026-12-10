# shot-adaptive imfil

ImFil needs stencil noise to shrink faster than its step h. fixed shots don't, so it fits noise. fix: N(h) = ⌈(σ̂/τh)²(h₀/h)^δ⌉ shots per circuit, τ = 0.3, δ = 0.5 ([proof](docs/theory.md)). benchmarked on equal shot budgets.

> rebuilt in 2026 from my 2024 A\*STAR IHPC internship. original code not kept.

![](figures/noise_to_scale.png)

| h | 0.5 | 0.125 | 2⁻⁵ | 2⁻⁷ | 2⁻⁸ |
|---|---|---|---|---|---|
| \|φ\|/h, 100 shots | 0.04 | 0.15 | 0.61 | 2.43 | 4.84 |
| \|φ\|/h, 1k shots | 0.01 | 0.04 | 0.16 | 0.68 | 1.21 |
| \|φ\|/h, SA-ImFil | 0.29 | 0.14 | 0.12 | 0.11 | – |
| shots/circuit, SA-ImFil | 10 | 78 | 1,229 | 54,355 | – |

Iris, median per scale.

![](figures/shot_schedule.png)

![](figures/learning_curves.png)

| task | qubits | params | train / test | budget (shots) |
|---|---|---|---|---|
| Iris | 2 | 12 | 105 / 45 | 2.1×10⁸ |
| Wine | 4 | 22 | 125 / 53 | 2.5×10⁸ |
| breast cancer | 5 | 26 | 398 / 171 | 8.0×10⁸ |

exact train loss / test acc, mean of 10 seeds. p: SA-ImFil vs method, Wilcoxon + Holm (▲ SA better, ▼ worse).

| method | Iris | p | Wine | p | Cancer | p |
|---|---|---|---|---|---|---|
| **SA-ImFil** | 1.032 / .749 | | 0.998 / .743 | | 0.537 / .866 | |
| ImFil, 100 | 1.029 / .722 | ▼ .85 | 0.993 / .728 | ▼ 1.0 | 0.535 / .868 | ▼ 1.0 |
| ImFil, 1k | 1.024 / .769 | ▼ .34 | 1.002 / .749 | ▲ 1.0 | 0.543 / .848 | ▲ .75 |
| ImFil, 10k | 1.141 / .633 | ▲ .018 | 1.385 / .496 | ▲ .018 | 0.692 / .825 | ▲ .018 |
| gCANS | **1.012** / .764 | ▼ .018 | 0.942 / .802 | ▼ .029 | 0.516 / .868 | ▼ .098 |
| CMA-ES, 100 | 1.021 / .718 | ▼ .55 | 0.950 / .774 | ▼ .027 | 0.508 / .867 | ▼ .031 |
| CMA-ES, 1k | 1.014 / .751 | ▼ .059 | 0.932 / .804 | ▼ .018 | **0.508** / .868 | ▼ .15 |
| SPSA, 100 | 1.019 / .760 | ▼ .34 | **0.931** / .830 | ▼ .027 | 0.509 / .873 | ▼ .068 |
| SPSA, 1k | 1.020 / .769 | ▼ .19 | 0.965 / .789 | ▼ .15 | 0.516 / .864 | ▼ .098 |
| COBYLA, 1k | 1.091 / .676 | ▲ .018 | 1.115 / .660 | ▲ .055 | 0.577 / .844 | ▲ .068 |

| median iterations | Iris | Wine | Cancer |
|---|---|---|---|
| SA-ImFil | 25 | 32 | 35 |
| gCANS | 304 | 205 | 248 |
| SPSA, 100 | ~10k | ~10k | ~10k |

SA-ImFil matches the best fixed shot count without picking one. CMA-ES, SPSA and gCANS still win.

std devs and per-task stats: [results/summary.md](results/summary.md). scikit-quant bug found on the way: [docs/upstream_bug.md](docs/upstream_bug.md). first SA-ImFil run had a bug, fixed and rerun without retuning (`results/main_v0.csv`).

```bash
pip install -r requirements.txt && python -m pytest tests -q
python experiments/run.py main --seeds 10 && python experiments/analyze.py
```

MIT
