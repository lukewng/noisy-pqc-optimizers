# shot-adaptive imfil

does implicit filtering actually work on quantum circuits if you respect its noise assumption? short answer: it stops
failing, but it still isn't the optimizer you want.

> grew out of my 2024 internship at A\*STAR IHPC (benchmarking ImFil for quantum ML). original code wasn't kept. the
> method, theory and experiments here are from 2026.

## the idea

ImFil's convergence theory needs the noise on its stencil to shrink faster than the stencil size h. with a fixed
number of shots it doesn't. shot noise sits at ~σ/√N while h keeps halving, so the finite differences turn into pure
noise. measured directly, |φ|/h doubles every scale and ends up ~5× the stencil at 100 shots.

fix: let ImFil tell the objective its current h (`scale_aware`) and spend

N(h) = ⌈(σ̂/τh)² (h₀/h)^δ⌉

shots per circuit. σ̂ comes free from the same measurements. for any δ > 0, limit points are stationary for the exact
loss. it's a corollary of Kelley's theorem plus a concentration bound, written up in [docs/theory.md](docs/theory.md).

![](figures/noise_to_scale.png)

## what came out

300 runs, 10 seeds, Iris / Wine / breast cancer on 2–5 qubits, every method on the same total shot budget.

| | Iris | Wine | Cancer |
|---|---|---|---|
| **SA-ImFil** | 1.032 | 0.998 | 0.537 |
| ImFil, 100 shots | 1.029 | 0.993 | 0.535 |
| ImFil, 1k | 1.024 | 1.002 | 0.543 |
| ImFil, 10k | 1.141 | 1.385 | 0.692 |
| gCANS (tuned) | **1.012** | 0.942 | 0.516 |
| CMA-ES, 1k | 1.014 | 0.932 | **0.508** |
| SPSA, 100 | 1.019 | **0.931** | 0.509 |
| COBYLA, 1k | 1.091 | 1.115 | 0.577 |

exact training loss, mean of 10 seeds. full tables with tests in [results/summary.md](results/summary.md).

- SA-ImFil matches the best fixed shot count you could have hand-picked, without picking one. picking wrong hurts
  (10k shots is significantly worse everywhere).
- it doesn't make ImFil competitive. CMA-ES, SPSA and gCANS all beat it, significantly on Wine.
- my read: it's the stencil, not the noise. ImFil gets 25–35 iterations out of the whole budget, gCANS 200–300, SPSA
  up to 10k. I haven't isolated that properly though.
- so: if you're running ImFil on hardware, adapt the shots. if you're picking an optimizer, pick something else.

![](figures/learning_curves.png)

## along the way

`scale_aware` has never worked in scikit-quant's python ImFil. the objective wrapper drops h. there's also a line
search that loops forever if the objective throws. repro + fix in [docs/upstream_bug.md](docs/upstream_bug.md),
worked around here without touching the library.

## caveats

- small problems (12–26 params), simulated shot noise only, no hardware noise.
- square loss has unbiased gradient estimators, which favours gCANS. cross-entropy might be a different story.
- hyperparameters fixed beforehand on separate seeds (`results/tuning.csv`). gCANS was tuned per task, SA-ImFil wasn't.
- the first SA-ImFil run had an incumbent-selection bug (N jittered within a scale). I fixed it and reran only
  SA-ImFil, without retuning. the old run is in `results/main_v0.csv`.

## run

```bash
pip install -r requirements.txt
python -m pytest tests -q
python experiments/run.py main --seeds 10      # ~40 min on 2 cores
python experiments/analyze.py
```

MIT. classifier architecture follows Qibo's example (see NOTICE).
