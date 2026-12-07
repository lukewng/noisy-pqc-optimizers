# Derivative-free optimizers for training variational quantum classifiers

How should you train a parameterized quantum circuit (PQC) when every cost evaluation is a noisy estimate from a
finite number of measurement shots? This repository benchmarks **Implicit Filtering (ImFil)**, an optimizer
designed for noisy objectives, against COBYLA, Nelder-Mead, Powell, BOBYQA, CMA-ES and SPSA. The task is training a
variational quantum classifier on the Iris dataset. The study covers shot noise, a fixed evaluation budget, model
size, an entanglement ablation and classical baselines.

> **About this repository.** This is a 2026 rebuild and extension of a project I did as a research intern at A\*STAR's
> Institute of High Performance Computing in 2024: *Assessing performance of Implicit Filtering optimizer in training
> parametrized quantum circuits for quantum machine learning tasks*. The original code was not kept. Section 1
> reproduces the original brief. Sections 2–5 extend it.

## TL;DR

1. **Original task (ImFil vs COBYLA, 10,000 shots).** ImFil reaches higher test accuracy than COBYLA in all six
   configurations (+1 to +7 percentage points). The gap is significant (p < 0.05, uncorrected) for two of them. The reason is *not* that
   ImFil makes better use of each evaluation: COBYLA actually descends faster at first. Under shot noise, COBYLA
   declares convergence after 94–450 evaluations and stops. ImFil keeps going.
2. **`nit` is misleading as a cost metric.** One ImFil iteration costs about 10–60 cost evaluations. One COBYLA
   iteration costs exactly one. Compare optimizers by **evaluations or shots consumed**, not iterations.
3. **Shot noise separates the optimizers.** Without noise, all seven reach 74–79% test accuracy. At 100 shots,
   COBYLA drops to 43% and Nelder-Mead to 47%. ImFil holds at 70%. But CMA-ES (74%) and SPSA (73%) are the most
   robust. ImFil stops itself after about 400–650 of its 2,000 evaluations. Restarting it until the budget is spent
   helps (68% → 73% at 1,000 shots), but not significantly at 10 seeds.
4. **Noise robustness and scalability trade off.** In noise-free training of larger models (up to 133 parameters),
   COBYLA reaches the lowest training cost in 13 of 20 configurations. CMA-ES and SPSA, the noise-robust ones,
   degrade badly as parameters grow (cost 0.74 and 0.67 vs 0.58 for COBYLA). **ImFil is the compromise:** never the
   best, never a collapse.
5. **More expressive circuits did not help.** Every model, from 7 to 133 parameters, converges to the same cost
   floor (~0.579). Extra parameters only make some optimizers fail.
6. **Entanglement is essential here, for a concrete reason.** Without CZ gates, the classifier drops to chance
   (34–37%). The label encoding asks qubit 1 to tell versicolor from virginica, and their reduced states on that
   qubit are nearly identical (Section 3).
7. **Classical models win.** Logistic regression and an RBF SVM reach 95–96% on three-class Iris using the *same*
   amplitude-encoded features. The best quantum model reaches 77%. On the binary versicolor-vs-virginica task they
   tie (~93%).

**Recommendation.** With noisy hardware-style evaluations, use **CMA-ES or SPSA for small models and ImFil when the
parameter count grows**, and budget by shots. In noise-free simulation, COBYLA is hard to beat. In no setting here
was ImFil the single best optimizer, but it was the only one that never failed badly.

## The model

The classifier rebuilds Qibo's
[variational classifier example](https://github.com/qiboteam/qibo/tree/main/examples/variational_classifier)
(Apache-2.0, see `NOTICE`):

- **Encoding.** Each Iris sample's 4 features are rescaled, squared, zero-padded to 2ⁿ and normalized. They become
  the amplitudes of an n-qubit state.
- **Ansatz.** Each of L layers applies rotations on every qubit, CZ gates, more rotations and more CZ gates, followed
  by a final rotation layer. Rotations are RY (`RY=True`) or RX-RZ-RX (`RY=False`, three times the parameters).
- **Output and loss.** ⟨Z⟩ of the ⌈log₂ classes⌉ measured qubits plus a trainable bias gives a ±1 code per class
  (|00⟩, |01⟩, |10⟩). The loss is the mean squared error. A sample counts as correct when all signs match its label.
- **Shot noise.** With `nshots=N`, measurement outcomes are sampled from a multinomial distribution with N shots.
  This reproduces the estimator noise of real hardware.

## What was built

| File | Purpose |
|---|---|
| `qclassifier.py` | `QuantumClassifier` with a single `minimize()` covering every `scipy.optimize` method, scikit-quant (`imfil`, `bobyqa`, `snobfit`, `nomad`), `imfil-restart`, `cma` and `spsa`. A wrapper enforces the same evaluation budget for all, records every cost value, stores the best-so-far parameters at checkpoints, and splits wall time into simulation and optimizer overhead. |
| `optimizers.py` | SPSA with Spall's gain schedule and automatic step calibration |
| `data.py` | Iris loading, the original amplitude encoding, seeded stratified 35/15-per-class splits |
| `benchmark.py` | All experiments, parallelized over seeds |
| `analyze.py` | Tables, paired statistics, figures and `results/summary.md` |
| `tests/` | The NumPy simulator matches Qibo to 1e-6, shot noise is unbiased, every optimizer respects the budget |

Engineering notes:

- **Speed.** The simulator builds the circuit unitary once per parameter vector and applies it to the whole dataset
  in one matrix product. That's fast enough for 1,800 training runs (about 2.5 M cost evaluations) on two CPU
  cores. `backend="qibo"` runs the original per-sample Qibo circuits.
- **Fair budgets.** Every optimizer gets the same budget of cost evaluations, and the cap sits outside the
  optimizers. ImFil, for instance, overshoots its own budget by up to ~200 evaluations because it finishes the
  current iteration first.
- **Paired seeds.** For a given seed, every optimizer sees the same data split, the same initial parameters and the
  same noise stream. Comparisons use paired Wilcoxon signed-rank tests, Holm-corrected across optimizers.
- **Noise-free scoring.** Final accuracies are computed on the trained parameters without shot noise. They measure
  what was learned, not readout noise.
- **`nit`.** scikit-quant hides ImFil's iteration count. The wrapper recovers it from ImFil's per-iteration history.
  COBYLA's `nit` equals its evaluation count.

## Results

All numbers are mean ± standard deviation over 10 seeds. Full tables are in
[`results/summary.md`](results/summary.md), and raw per-run data are in `results/*.csv`.

### 1. Original task: ImFil vs COBYLA

Iris (3 classes), 2 qubits, 1–3 layers, RY and RX-RZ-RX, 10,000 shots per evaluation, budget 2,000 evaluations.

| ansatz | layers | params | optimizer | train acc | test acc | time [s] | nit | nfev | p |
|---|---|---|---|---|---|---|---|---|---|
| RY | 1 | 8 | ImFil | 0.655 ± 0.119 | 0.678 ± 0.120 | 0.09 | 32 | 382 | 0.40 |
| | | | COBYLA | 0.629 ± 0.080 | 0.647 ± 0.089 | 0.07 | 94 | 94 | |
| RY | 2 | 12 | ImFil | 0.703 ± 0.064 | 0.718 ± 0.079 | 0.13 | 32 | 566 | 0.07 |
| | | | COBYLA | 0.649 ± 0.066 | 0.651 ± 0.085 | 0.12 | 143 | 143 | |
| RY | 3 | 16 | ImFil | 0.720 ± 0.014 | 0.731 ± 0.077 | 0.18 | 30 | 677 | 0.35 |
| | | | COBYLA | 0.690 ± 0.058 | 0.718 ± 0.059 | 0.16 | 179 | 179 | |
| RX-RZ-RX | 1 | 20 | ImFil | 0.713 ± 0.033 | 0.722 ± 0.058 | 0.29 | 34 | 985 | **0.04** |
| | | | COBYLA | 0.651 ± 0.051 | 0.660 ± 0.039 | 0.23 | 233 | 233 | |
| RX-RZ-RX | 2 | 32 | ImFil | 0.724 ± 0.035 | 0.747 ± 0.062 | 0.62 | 34 | 1564 | 0.13 |
| | | | COBYLA | 0.677 ± 0.047 | 0.707 ± 0.062 | 0.43 | 340 | 340 | |
| RX-RZ-RX | 3 | 44 | ImFil | 0.733 ± 0.017 | 0.762 ± 0.098 | 0.95 | 30 | 1884 | **0.008** |
| | | | COBYLA | 0.687 ± 0.042 | 0.700 ± 0.060 | 0.71 | 450 | 450 | |

p: paired Wilcoxon signed-rank test on test accuracy. The accuracies are close to the ~70% train / ~73% test that
the Qibo tutorial reports for its larger 4-qubit, 5-layer model.

![ImFil vs COBYLA accuracy](figures/supervisor_accuracy.png)

**Is the more powerful model harder to train?** It depends on the optimizer. ImFil's test accuracy rises steadily
with model power, from 0.68 (RY, 1 layer) to 0.76 (RX-RZ-RX, 3 layers). It pays for this in evaluations: 382 for 8
parameters, 1,884 for 44. COBYLA peaks at 0.72 with RY and 3 layers, and gains nothing from RX-RZ-RX: its training
accuracy stays at 0.65–0.69. That matches the brief's warning that more powerful models can be harder to train. Here,
though, the cause is COBYLA stopping early under noise, not the model itself (compare Section 4).

**Training time** is dominated by the cost function, which is fast in simulation. On hardware, time would scale
with evaluations × shots, so `nfev` is the number that transfers.

**Cost during training (Bonus 1).** The x-axis counts cost evaluations rather than iterations, because the two
optimizers' iterations cost very different amounts.

![cost vs evaluation](figures/cost_vs_evaluation.png)

COBYLA's best-so-far cost falls *faster* than ImFil's over the first ~100 evaluations. Then it stops: the noisy cost
convinces COBYLA's trust region to shrink below tolerance. ImFil keeps exploring and finishes lower. The spikes in the
raw ImFil trace are its stencil probing far points of the parameter box. That is how it avoids being trapped by
noise.

### 2. Shot noise (7 optimizers)

2 qubits, 2 layers, RY, shots ∈ {exact, 10,000, 1,000, 100}, budget 2,000 evaluations.

| optimizer | exact | 10,000 | 1,000 | 100 | evaluations used (exact / 100 shots) |
|---|---|---|---|---|---|
| ImFil | 0.75 ± 0.07 | 0.72 ± 0.08 | 0.68 ± 0.10 | 0.70 ± 0.08 | 650 / 412 |
| ImFil + restarts | 0.75 ± 0.07 | 0.74 ± 0.07 | 0.73 ± 0.06 | 0.71 ± 0.05 | 2000 / 2000 |
| BOBYQA | 0.76 ± 0.06 | 0.74 ± 0.03 | 0.74 ± 0.05 | 0.69 ± 0.07 | 2000 / 2000 |
| COBYLA | 0.76 ± 0.05 | 0.65 ± 0.09 | 0.60 ± 0.11 | **0.43 ± 0.11** | 945 / 104 |
| Nelder-Mead | 0.79 ± 0.06 | 0.71 ± 0.08 | 0.65 ± 0.13 | **0.47 ± 0.11** | 2000 / 2000 |
| Powell | 0.76 ± 0.06 | 0.70 ± 0.07 | 0.69 ± 0.06 | 0.66 ± 0.13 | 1548 / 837 |
| CMA-ES | 0.77 ± 0.06 | 0.76 ± 0.06 | 0.74 ± 0.05 | **0.74 ± 0.07** | 2000 / 2000 |
| SPSA | 0.74 ± 0.07 | 0.76 ± 0.05 | 0.75 ± 0.06 | 0.73 ± 0.07 | 2000 / 2000 |

![final accuracy vs shots](figures/noise_final_accuracy.png)

At 100 shots, ImFil beats COBYLA and Nelder-Mead significantly (Holm-corrected p = 0.014 each). Against CMA-ES, SPSA,
BOBYQA and Powell, no difference is significant at any noise level with 10 seeds.

**Accuracy per quantum resource.** The next figure plots what each optimizer had achieved after a given total number
of shots (checkpoints × shots × 105 training samples):

![accuracy vs shots consumed](figures/accuracy_vs_shots_consumed.png)

With very small budgets, COBYLA (at 10,000 shots) and CMA-ES (at 100 shots) make the fastest progress. Past ~4×10⁸
shots at 10,000 shots per evaluation, the stochastic and model-based methods (CMA-ES, SPSA, BOBYQA, ImFil with
restarts) pull ahead and keep improving. COBYLA and Nelder-Mead stay flat. The figure also shows the cost of plain
ImFil's early stop: its curve flattens wherever it terminated.

**Optimizer overhead.** Median time per evaluation spent outside the cost function: SPSA 0.01 ms, Powell 0.01 ms,
Nelder-Mead 0.02 ms, CMA-ES 0.04 ms, ImFil 0.05 ms, COBYLA 0.8 ms, BOBYQA 4.6 ms. BOBYQA rebuilds a quadratic
model at every step. For a 26-parameter model, that's over 90 ms per evaluation, which is why the noise sweep uses
the RY ansatz.

### 3. Entanglement ablation

| ansatz | layers | with CZ (ImFil, COBYLA, CMA-ES; all layers) | without CZ |
|---|---|---|---|
| RY | 1–3 | 0.70–0.77 | 0.35–0.37 |
| RX-RZ-RX | 1–3 | 0.72–0.77 | 0.34–0.38 |

Without entanglement, every optimizer drops to chance (1/3), so this isn't an optimization failure. A circuit with
no entanglers acts on each qubit separately. Each output ⟨Z⟩ then depends only on its own qubit's reduced state,
and an affine function of a Bloch vector can only draw one straight cut through it. In the original encoding:

- **Qubit 1** must separate virginica from the rest. But the mean reduced Bloch vectors (x, z) of versicolor
  (0.94, 0.29) and virginica (0.93, 0.17) on that qubit almost coincide.
- **Qubit 0** must separate versicolor from the rest. But versicolor is the *middle* class along that qubit's z-axis
  (setosa 0.99, versicolor 0.34, virginica −0.11).

Neither job is possible with one cut. The CZ gates let the circuit move information between qubits, which is what
makes the problem solvable. This contrasts with the large benchmark study of Bowles et al. (2024), where removing
entanglement often did *not* hurt. In this model, entanglement matters because of how the labels map to qubits, not
because of any quantum advantage.

### 4. Trainability vs model size

Versicolor vs virginica (the non-linearly-separable pair), noise-free, 2 and 4 qubits, 1–5 layers, budget 3,000.
Test accuracy saturates at 0.92–0.93 (two errors in 30) for most runs, so trainability is measured by the final
training cost.

![trainability](figures/trainability.png)

| largest models (4 qubits, RX-RZ-RX, 85–133 params) | ImFil | COBYLA | Powell | CMA-ES | SPSA |
|---|---|---|---|---|---|
| mean final training cost | 0.603 | **0.583** | 0.592 | 0.743 | 0.671 |

Across all 20 configurations, COBYLA reaches the lowest mean training cost in 13, CMA-ES in 5 and ImFil in 2.

This answers the brief's trainability question directly. More parameters never lowered the reachable cost (~0.579
for 7 parameters and for 133). With a fixed budget, they only make some optimizers fail. CMA-ES needs more
generations as dimension grows, and SPSA's single random direction per step carries less information.

### 5. Classical baselines

Same seeds, same splits:

| task | model | features | test acc |
|---|---|---|---|
| Iris, 3 classes | logistic regression | encoded | 0.953 ± 0.027 |
| | RBF SVM | encoded | 0.964 ± 0.021 |
| | MLP, one hidden layer of 2 units (19 params) | raw | 0.951 ± 0.040 |
| | **best quantum** (RX-RZ-RX, 1 layer, CMA-ES) | encoded | 0.773 ± 0.062 |
| versicolor vs virginica | logistic regression | encoded | 0.927 ± 0.041 |
| | RBF SVM | encoded | 0.953 ± 0.028 |
| | **best quantum** (2 qubits, RX-RZ-RX, 2 layers, CMA-ES) | encoded | 0.933 ± 0.038 |

The "best quantum" rows are chosen after seeing test results, so they are optimistic. On three-class Iris, a linear
classifier on the same encoded features beats the quantum model by ~18 points. The limit is the model, not the data
encoding.

## Limitations

- **Small problem.** Iris on 2–4 qubits is a small test bed. The conclusions about optimizers are the transferable
  part. The accuracies are not.
- **Default settings.** Optimizers run with their library defaults (CMA-ES σ₀ = 0.5; SPSA calibrated to a 0.2-rad
  first step). Bonet-Monroig et al. (2023) show that tuning can reorder optimizers, CMA-ES and SPSA especially.
- **Shot noise only.** Gate errors, decoherence and readout errors are not modelled.
- **Ten seeds.** That's enough to detect large effects (COBYLA's collapse under noise) but not 2–3 point differences
  between the robust optimizers.
- **Two optimizers dropped.** SnobFit (SQSnobFit) fails on current NumPy versions (it builds ragged arrays, an
  error since NumPy 1.24). NOMAD needs the separate SQNomad/PyNomad package, which was not included.
- **Biased incumbent under noise.** Every optimizer returns its *best observed* noisy cost. At 100 shots, that
  incumbent is partly the luckiest noise draw.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q                       # simulator vs Qibo, budgets, shot noise
python benchmark.py all --seeds 10 --workers 4  # ~1 h on 2 cores
python analyze.py                               # figures/ and results/summary.md
```

Single experiments: `python benchmark.py {supervisor,noise,noise_restart,entanglement,trainability,classical}`.

Using the classifier directly:

```python
import numpy as np
from data import load_task
from qclassifier import QuantumClassifier

d = load_task("iris3", nqubits=2, seed=0)
qc = QuantumClassifier(nclasses=3, nqubits=2, nlayers=2, RY=True)
x0 = qc.initial_parameters(np.random.default_rng(0))
res = qc.minimize(x0, d["train"]["kets"], d["train"]["labels"],
                  nshots=1000, method="imfil", budget=2000, seed=0)
print(res.nfev, res.nit, qc.accuracy(res.x, d["test"]["kets"], d["test"]["labels"]))
# method can be "cobyla", "nelder-mead", "powell", any other scipy method,
# "imfil", "imfil-restart", "bobyqa", "cma" or "spsa"
```

## References

- C. T. Kelley, *Implicit Filtering*, SIAM (2011).
- W. Lavrijsen, A. Tudor, J. Müller, C. Iancu, W. de Jong, "Classical optimizers for noisy intermediate-scale quantum
  devices", IEEE QCE (2020), arXiv:2004.03004. *(scikit-quant)*
- X. Bonet-Monroig et al., "Performance comparison of optimization methods on variational quantum algorithms",
  Phys. Rev. A 107, 032407 (2023), arXiv:2111.13454.
- J. Bowles, S. Ahmed, M. Schuld, "Better than classical? The subtle art of benchmarking quantum machine learning
  models", arXiv:2403.07059 (2024).
- J. C. Spall, "Implementation of the simultaneous perturbation algorithm for stochastic optimization", IEEE Trans.
  Aerosp. Electron. Syst. 34, 817 (1998).
- N. Hansen, "The CMA evolution strategy: a tutorial", arXiv:1604.00772.
- M. J. D. Powell, "A direct search optimization method that models the objective and constraint functions by linear
  interpolation" (COBYLA), 1994. C. Cartis et al., "Improving the flexibility and robustness of model-based
  derivative-free optimization solvers" (Py-BOBYQA), ACM TOMS 45 (2019).
- S. Efthymiou et al., "Qibo: a framework for quantum simulation with hardware acceleration", Quantum Sci. Technol.
  7, 015018 (2022).

## License

MIT (see `LICENSE`). `qclassifier.py` is derived from Qibo's Apache-2.0 example (see `NOTICE`).
