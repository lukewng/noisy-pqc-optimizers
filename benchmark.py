"""Benchmark runner for all experiments.

Experiments (python benchmark.py <name> [--seeds 10] [--workers 2]):

  supervisor     The original task: ImFil vs COBYLA, Iris (3 classes), 2 qubits,
                 1-3 layers, RY=True/False, 10,000 shots, 10 seeds. Records
                 train/test accuracy, training time, nit, nfev and cost traces.
  noise          Shot-noise sweep: 7 optimizers x shots in {exact, 10000, 1000,
                 100}, 2 qubits, 2 layers, RY=True. Stores the incumbent at
                 budget checkpoints, giving accuracy as a function of the
                 number of shots consumed.
  noise_restart  As "noise", for ImFil restarted from its incumbent until the
                 budget is spent (ImFil otherwise stops early, see README).
  entanglement   Ablation: the same models with and without CZ gates (exact).
  trainability   Versicolor vs virginica (the non-separable pair), 2 and 4
                 qubits, 1-5 layers, RY=True/False, 5 optimizers (exact).
  classical      Logistic regression, RBF-SVM and a small MLP on the same
                 seeded splits, on raw and on amplitude-encoded features.

Every run gets the same evaluation budget. The data split, initial parameters,
shot noise and optimizer randomness all derive from the seed, so runs with
the same seed are paired across optimizers.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data import load_task
from qclassifier import QuantumClassifier

RESULTS = Path(__file__).parent / "results"
ALL_OPTIMIZERS = ["imfil", "bobyqa", "cobyla", "nelder-mead", "powell", "cma", "spsa"]
CHECKPOINTS = (25, 50, 100, 200, 400, 800, 1200, 1600, 2000)


def configs(name: str, seeds: int):
    s = range(seeds)
    if name == "supervisor":
        for L, RY, opt, seed in itertools.product([1, 2, 3], [True, False],
                                                  ["imfil", "cobyla"], s):
            yield dict(task="iris3", nqubits=2, nlayers=L, RY=RY, entangling=True,
                       method=opt, nshots=10000, budget=2000, seed=seed,
                       keep_history=True)
    elif name == "noise":
        for shots, opt, seed in itertools.product([None, 10000, 1000, 100],
                                                  ALL_OPTIMIZERS, s):
            yield dict(task="iris3", nqubits=2, nlayers=2, RY=True, entangling=True,
                       method=opt, nshots=shots, budget=2000, seed=seed,
                       checkpoints=CHECKPOINTS)
    elif name == "noise_restart":
        for shots, seed in itertools.product([None, 10000, 1000, 100], s):
            yield dict(task="iris3", nqubits=2, nlayers=2, RY=True, entangling=True,
                       method="imfil-restart", nshots=shots, budget=2000, seed=seed,
                       checkpoints=CHECKPOINTS)
    elif name == "entanglement":
        for L, RY, ent, opt, seed in itertools.product(
                [1, 2, 3], [True, False], [True, False],
                ["imfil", "cobyla", "cma"], s):
            yield dict(task="iris3", nqubits=2, nlayers=L, RY=RY, entangling=ent,
                       method=opt, nshots=None, budget=2000, seed=seed)
    elif name == "trainability":
        for nq, L, RY, opt, seed in itertools.product(
                [2, 4], [1, 2, 3, 4, 5], [True, False],
                ["imfil", "cobyla", "powell", "cma", "spsa"], s):
            yield dict(task="versicolor_virginica", nqubits=nq, nlayers=L, RY=RY,
                       entangling=True, method=opt, nshots=None, budget=3000,
                       seed=seed)
    else:
        raise ValueError(name)


def run_one(cfg: dict) -> dict:
    warnings.filterwarnings("ignore")
    d = load_task(cfg["task"], cfg["nqubits"], cfg["seed"])
    qc = QuantumClassifier(d["nclasses"], cfg["nqubits"], cfg["nlayers"],
                           RY=cfg["RY"], entangling=cfg["entangling"])
    # Initial parameters depend only on the seed and the model, so every
    # optimizer starts from the same point for a given seed.
    x0 = qc.initial_parameters(np.random.default_rng(10_000 + cfg["seed"]))
    tr, te = d["train"], d["test"]
    res = qc.minimize(x0, tr["kets"], tr["labels"], nshots=cfg["nshots"],
                      method=cfg["method"], budget=cfg["budget"],
                      seed=20_000 + cfg["seed"],
                      checkpoints=cfg.get("checkpoints", ()))

    # Final metrics are evaluated exactly (noise-free) so that the comparison
    # reflects the quality of the trained parameters, not readout noise.
    row = {k: v for k, v in cfg.items() if k not in ("checkpoints", "keep_history")}
    row.update(
        nparams=qc.nparams,
        nfev=res.nfev, nit=res.nit,
        train_cost=qc.cost_function(res.x, tr["kets"], tr["labels"]),
        train_acc=qc.accuracy(res.x, tr["kets"], tr["labels"]),
        test_acc=qc.accuracy(res.x, te["kets"], te["labels"]),
        wall_time=res.wall_time, objective_time=res.objective_time,
        optimizer_overhead=res.optimizer_overhead,
        budget_exhausted=res.budget_exhausted,
    )
    for c, x in sorted(res.checkpoints.items()):
        row[f"test_acc@{c}"] = qc.accuracy(x, te["kets"], te["labels"])
        row[f"train_cost@{c}"] = qc.cost_function(x, tr["kets"], tr["labels"])
    if cfg.get("keep_history"):
        row["history"] = json.dumps([round(float(h), 5) for h in res.history])
    return row


def run_classical(seeds: int) -> list[dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    models = {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)),
        "svm_rbf": lambda: make_pipeline(StandardScaler(), SVC()),
        # One hidden layer of 2 units: 13-19 trainable parameters, the same
        # scale as the 2-qubit quantum models (8-44).
        "mlp_tiny": lambda: make_pipeline(
            StandardScaler(), MLPClassifier((2,), max_iter=5000, random_state=0)),
    }
    rows = []
    for task, nq, seed, (name, make) in itertools.product(
            ["iris3", "versicolor_virginica"], [2], range(seeds), models.items()):
        d = load_task(task, nq, seed)
        for feats in ("raw", "encoded"):
            key = "features" if feats == "raw" else "kets"
            m = make().fit(d["train"][key], d["train"]["y"])
            rows.append(dict(task=task, model=name, features=feats, seed=seed,
                             train_acc=m.score(d["train"][key], d["train"]["y"]),
                             test_acc=m.score(d["test"][key], d["test"]["y"])))
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    import pandas as pd

    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {len(rows)} rows to {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=["supervisor", "noise", "noise_restart",
                                          "entanglement",
                                          "trainability", "classical", "all"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args()
    RESULTS.mkdir(exist_ok=True)

    names = (["supervisor", "noise", "noise_restart", "entanglement",
              "trainability", "classical"]
             if args.experiment == "all" else [args.experiment])
    for name in names:
        if name == "classical":
            write_csv(run_classical(args.seeds), RESULTS / "classical.csv")
            continue
        cfgs = list(configs(name, args.seeds))
        print(f"{name}: {len(cfgs)} runs on {args.workers} workers")
        with Pool(args.workers) as pool:
            rows = []
            for i, row in enumerate(pool.imap_unordered(run_one, cfgs, chunksize=1)):
                rows.append(row)
                if (i + 1) % 50 == 0:
                    print(f"  {i + 1}/{len(cfgs)}", flush=True)
        write_csv(rows, RESULTS / f"{name}.csv")


if __name__ == "__main__":
    main()
