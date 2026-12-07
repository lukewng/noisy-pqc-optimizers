"""Tables, statistics and figures from results/*.csv.

Usage: python analyze.py
Writes figures/*.png and results/summary.md.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
NTRAIN = {"iris3": 105, "versicolor_virginica": 70}
ORDER = ["imfil", "bobyqa", "cobyla", "nelder-mead", "powell", "cma", "spsa"]
NOISE_ORDER = ORDER + ["imfil-restart"]
LABEL = {"imfil": "ImFil", "imfil-restart": "ImFil + restarts", "bobyqa": "BOBYQA", "cobyla": "COBYLA",
         "nelder-mead": "Nelder-Mead", "powell": "Powell", "cma": "CMA-ES",
         "spsa": "SPSA"}
COLOR = {"imfil": "#d62728", "bobyqa": "#9467bd", "cobyla": "#1f77b4",
         "nelder-mead": "#8c564b", "powell": "#2ca02c", "cma": "#ff7f0e",
         "spsa": "#7f7f7f", "imfil-restart": "#e377c2"}
ANSATZ = {True: "RY", False: "RX-RZ-RX"}

out: list[str] = []


def md(text: str = "") -> None:
    out.append(text)


def pm(series: pd.Series, digits=3) -> str:
    return f"{series.mean():.{digits}f} ± {series.std(ddof=1):.{digits}f}"


def paired_p(a: pd.Series, b: pd.Series) -> float:
    """Two-sided Wilcoxon signed-rank p-value for paired samples (NaN if identical)."""
    diff = a.to_numpy() - b.to_numpy()
    if np.allclose(diff, 0):
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(wilcoxon(a, b, zero_method="zsplit").pvalue)


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(((p, k) for k, p in pvals.items() if not np.isnan(p)))
    m, adj, running = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return {k: adj.get(k, np.nan) for k in pvals}


def table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


# --- 1. supervisor task ---------------------------------------------------------

def supervisor() -> None:
    d = pd.read_csv(RES / "supervisor.csv")
    md("## 1. Original task: ImFil vs COBYLA (Iris, 2 qubits, 10,000 shots)\n")
    rows = []
    for (L, RY), g in d.groupby(["nlayers", "RY"]):
        a = g[g.method == "imfil"].sort_values("seed")
        b = g[g.method == "cobyla"].sort_values("seed")
        for name, s in (("ImFil", a), ("COBYLA", b)):
            rows.append({
                "ansatz": ANSATZ[RY], "layers": L, "params": int(s.nparams.iloc[0]),
                "optimizer": name, "train acc": pm(s.train_acc), "test acc": pm(s.test_acc),
                "time [s]": pm(s.wall_time, 2), "nit": pm(s.nit, 0), "nfev": pm(s.nfev, 0),
                "p (test acc)": "" if name == "COBYLA" else
                f"{paired_p(a.test_acc.reset_index(drop=True), b.test_acc.reset_index(drop=True)):.3f}",
            })
    md(table(pd.DataFrame(rows).sort_values(["ansatz", "layers"], ascending=[False, True])))
    md("\nMean ± standard deviation over 10 seeds (data split, initial parameters and "
       "shot noise all vary with the seed). p is a two-sided paired Wilcoxon "
       "signed-rank test on test accuracy, ImFil vs COBYLA.\n")

    # Accuracy figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, RY in zip(axes, (True, False)):
        g = d[d.RY == RY]
        for j, (m, off) in enumerate((("imfil", -0.2), ("cobyla", 0.2))):
            s = g[g.method == m].groupby("nlayers")
            for k, (metric, hatch) in enumerate((("train_acc", ""), ("test_acc", "//"))):
                mean, std = s[metric].mean(), s[metric].std()
                x = mean.index + off + (k - 0.5) * 0.18
                ax.bar(x, mean, 0.18, yerr=std, color=COLOR[m], alpha=0.85,
                       hatch=hatch, edgecolor="white", capsize=3,
                       label=f"{LABEL[m]} {'test' if k else 'train'}")
        ax.set_title(f"{ANSATZ[RY]} ansatz")
        ax.set_xlabel("layers")
        ax.set_xticks([1, 2, 3])
        ax.axhline(1 / 3, ls=":", c="k", lw=0.8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0, 1)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("ImFil vs COBYLA, 10,000 shots (mean ± std over 10 seeds; dotted: chance)")
    fig.tight_layout()
    fig.savefig(FIG / "supervisor_accuracy.png", dpi=150)
    plt.close(fig)

    # Bonus 1: cost vs evaluation
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
    for i, RY in enumerate((True, False)):
        for j, L in enumerate((1, 2, 3)):
            ax = axes[i, j]
            g = d[(d.RY == RY) & (d.nlayers == L)]
            for m in ("imfil", "cobyla"):
                traces = [np.array(json.loads(h)) for h in g[g.method == m].history]
                n = max(len(t) for t in traces)
                best = np.full((len(traces), n), np.nan)
                for r, t in enumerate(traces):
                    b = np.minimum.accumulate(t)
                    best[r, :len(b)] = b
                    best[r, len(b):] = b[-1]
                    if r == 0:
                        ax.plot(np.arange(1, len(t) + 1), t, color=COLOR[m], lw=0.4,
                                alpha=0.35)
                x = np.arange(1, n + 1)
                ax.plot(x, np.median(best, 0), color=COLOR[m], lw=2, label=LABEL[m])
                ax.fill_between(x, *np.percentile(best, [25, 75], 0),
                                color=COLOR[m], alpha=0.2)
            ax.set_xscale("log")
            ax.set_ylim(0.9, 3.2)  # clips ImFil's exploratory probes of the box edges
            ax.set_title(f"{ANSATZ[RY]}, {L} layer{'s' if L > 1 else ''}")
            ax.grid(alpha=0.3)
            if i == 1:
                ax.set_xlabel("cost-function evaluation")
            if j == 0:
                ax.set_ylabel("training cost (square loss)")
    axes[0, 0].legend()
    fig.suptitle("Cost during training: median best-so-far (line), interquartile range "
                 "(band), raw noisy cost of one run (faint, clipped)")
    fig.tight_layout()
    fig.savefig(FIG / "cost_vs_evaluation.png", dpi=150)
    plt.close(fig)


# --- 2. shot noise --------------------------------------------------------------

def noise() -> None:
    d = pd.read_csv(RES / "noise.csv")
    if (RES / "noise_restart.csv").exists():
        d = pd.concat([d, pd.read_csv(RES / "noise_restart.csv")], ignore_index=True)
    d["shots"] = d.nshots.fillna(0).astype(int)
    opts = [m for m in NOISE_ORDER if m in set(d.method)]
    levels = [0, 10000, 1000, 100]
    names = {0: "exact", 10000: "10,000", 1000: "1,000", 100: "100"}

    md("## 2. Shot noise (Iris, 2 qubits, 2 layers, RY, budget 2,000 evaluations)\n")
    rows = []
    for m in opts:
        r = {"optimizer": LABEL[m]}
        for s in levels:
            g = d[(d.method == m) & (d.shots == s)]
            r[f"test acc, {names[s]}"] = pm(g.test_acc, 2)
        for s in levels:
            g = d[(d.method == m) & (d.shots == s)]
            r[f"median nfev, {names[s]}"] = int(g.nfev.median())
        rows.append(r)
    md(table(pd.DataFrame(rows)))
    md("\nTest accuracy is evaluated noise-free on the trained parameters. "
       "nfev below 2,000 means the optimizer stopped on its own.\n")

    md("Paired Wilcoxon tests, ImFil vs each optimizer on final test accuracy "
       "(Holm-corrected within each shot level; + means ImFil better):\n")
    rows = []
    for s in levels:
        a = d[(d.method == "imfil") & (d.shots == s)].sort_values("seed").test_acc.reset_index(drop=True)
        ps, signs = {}, {}
        for m in opts[1:]:
            b = d[(d.method == m) & (d.shots == s)].sort_values("seed").test_acc.reset_index(drop=True)
            ps[m] = paired_p(a, b)
            signs[m] = "+" if a.mean() > b.mean() else "−"
        adj = holm(ps)
        rows.append({"shots": names[s], **{LABEL[m]: (f"{signs[m]} {adj[m]:.3f}"
                                                       if not np.isnan(adj[m]) else "tie")
                                            for m in opts[1:]}})
    md(table(pd.DataFrame(rows)))
    md()

    # Final accuracy vs shots
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(levels))
    for k, m in enumerate(opts):
        g = d[d.method == m].groupby("shots").test_acc
        mean = g.mean().reindex(levels)
        sem = (g.std() / np.sqrt(g.count())).reindex(levels)
        ax.errorbar(x + (k - 3.5) * 0.04, mean, yerr=sem, marker="o", capsize=3,
                    color=COLOR[m], label=LABEL[m], lw=2 if m.startswith("imfil") else 1.2)
    ax.set_xticks(x, [names[s] for s in levels])
    ax.set_xlabel("shots per circuit evaluation")
    ax.set_ylabel("test accuracy (mean ± s.e.m.)")
    ax.set_title("Final test accuracy as shot noise increases")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "noise_final_accuracy.png", dpi=150)
    plt.close(fig)

    # Accuracy vs total shots consumed
    cps = sorted(int(c.split("@")[1]) for c in d.columns if c.startswith("test_acc@"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for ax, s in zip(axes, (10000, 1000, 100)):
        g = d[d.shots == s]
        for m in opts:
            h = g[g.method == m]
            acc = np.array([h[f"test_acc@{c}"].mean() for c in cps])
            shots_used = np.array(cps) * s * NTRAIN["iris3"]
            ax.plot(shots_used, acc, marker="o", ms=3, color=COLOR[m], label=LABEL[m],
                    lw=2 if m.startswith("imfil") else 1.2)
        ax.set_xscale("log")
        ax.set_title(f"{names[s]} shots per evaluation")
        ax.set_xlabel("total shots consumed")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy of incumbent (mean of 10 seeds)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Accuracy per quantum resource: what each optimizer has achieved after "
                 "a given number of shots")
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_vs_shots_consumed.png", dpi=150)
    plt.close(fig)

    # Optimizer overhead
    e = d[d.shots == 0].copy()
    e["overhead_ms_per_eval"] = 1e3 * e.optimizer_overhead / e.nfev
    o = e.groupby("method").overhead_ms_per_eval.median().reindex(opts)
    md("Classical optimizer overhead (median wall time spent outside the cost "
       "function, per evaluation, exact simulation):\n")
    md(table(pd.DataFrame({"optimizer": [LABEL[m] for m in o.index],
                           "overhead [ms/eval]": o.round(3).values})))
    md()


# --- 3. entanglement ------------------------------------------------------------

def entanglement() -> None:
    d = pd.read_csv(RES / "entanglement.csv")
    md("## 3. Entanglement ablation (Iris, 2 qubits, exact simulation)\n")
    rows = []
    for (RY, L), g in d.groupby(["RY", "nlayers"]):
        r = {"ansatz": ANSATZ[RY], "layers": L}
        for m in ("imfil", "cobyla", "cma"):
            a = g[(g.method == m) & g.entangling].sort_values("seed").test_acc.reset_index(drop=True)
            b = g[(g.method == m) & ~g.entangling].sort_values("seed").test_acc.reset_index(drop=True)
            r[f"{LABEL[m]}: with CZ"] = pm(a, 2)
            r[f"{LABEL[m]}: no CZ"] = pm(b, 2)
        a = g[g.entangling].groupby("seed").test_acc.max()
        b = g[~g.entangling].groupby("seed").test_acc.max()
        r["best-of-3, with − without"] = f"{(a - b).mean():+.3f} (p={paired_p(a, b):.2f})"
        rows.append(r)
    md(table(pd.DataFrame(rows).sort_values(["ansatz", "layers"], ascending=[False, True])))
    md("\nTest accuracy, mean ± std over 10 seeds. The last column compares the best "
       "of the three optimizers per seed, paired Wilcoxon test.\n")


# --- 4. trainability ------------------------------------------------------------

def trainability() -> None:
    d = pd.read_csv(RES / "trainability.csv")
    opts = ["imfil", "cobyla", "powell", "cma", "spsa"]
    md("## 4. Trainability vs model size (versicolor vs virginica, exact, budget 3,000)\n")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col")
    for j, nq in enumerate((2, 4)):
        g = d[d.nqubits == nq]
        for m in opts:
            for RY, ls in ((True, "-"), (False, "--")):
                h = g[(g.method == m) & (g.RY == RY)].groupby("nparams")
                axes[0, j].plot(h.train_cost.mean(), ls, marker="o", ms=3,
                                color=COLOR[m],
                                label=f"{LABEL[m]} ({ANSATZ[RY]})")
                axes[1, j].plot(h.test_acc.mean(), ls, marker="o", ms=3, color=COLOR[m])
        axes[0, j].set_title(f"{nq} qubits")
        axes[1, j].set_xlabel("trainable parameters")
        for i in range(2):
            axes[i, j].set_xscale("log")
            axes[i, j].grid(alpha=0.3)
    axes[0, 0].set_ylabel("final training cost (mean)")
    axes[1, 0].set_ylabel("test accuracy (mean)")
    axes[0, 1].legend(fontsize=7, ncol=2)
    fig.suptitle("Extra parameters do not lower the cost floor; at a fixed budget they "
                 "make CMA-ES and SPSA fail (solid: RY, dashed: RX-RZ-RX; 1-5 layers)")
    fig.tight_layout()
    fig.savefig(FIG / "trainability.png", dpi=150)
    plt.close(fig)

    rows = []
    for (nq, RY, L), g in d.groupby(["nqubits", "RY", "nlayers"]):
        r = {"qubits": nq, "ansatz": ANSATZ[RY], "layers": L,
             "params": int(g.nparams.iloc[0])}
        cost = g.groupby("method").train_cost.mean()
        for m in opts:
            r[LABEL[m]] = f"{cost[m]:.3f}"
        r["lowest cost"] = LABEL[cost.idxmin()]
        r["test acc range"] = (f"{g.groupby('method').test_acc.mean().min():.2f}–"
                               f"{g.groupby('method').test_acc.mean().max():.2f}")
        rows.append(r)
    md(table(pd.DataFrame(rows).sort_values(["qubits", "ansatz", "layers"],
                                            ascending=[True, False, True])))
    md("\nMean final training cost (square loss, lower is better) over 10 seeds, and "
       "the range of mean test accuracy across the five optimizers. Test accuracy "
       "saturates near 0.93 (two errors in 30), so training cost is the measure of "
       "trainability here.\n")

    wins = pd.DataFrame(rows)["lowest cost"].value_counts()
    md("Configurations (of 20) in which each optimizer reaches the lowest mean "
       "training cost: " + ", ".join(f"{k} {v}" for k, v in wins.items()) + ".\n")

    # Paired comparison per optimizer pair at the largest models
    big = d[(d.nqubits == 4) & (d.nparams >= 85)]
    md("Largest models (4 qubits, RX-RZ-RX, 3-5 layers, 85-133 parameters), mean "
       "training cost: " + ", ".join(
           f"{LABEL[m]} {big[big.method == m].train_cost.mean():.3f}" for m in opts)
       + ".\n")


# --- 5. classical baselines -----------------------------------------------------

def classical() -> None:
    c = pd.read_csv(RES / "classical.csv")
    md("## 5. Classical baselines on the same splits\n")
    rows = []
    for (task, model, feats), g in c.groupby(["task", "model", "features"]):
        rows.append({"task": task, "model": model, "features": feats,
                     "test acc": pm(g.test_acc, 3)})
    q1 = pd.read_csv(RES / "entanglement.csv")
    q1 = q1[q1.entangling].groupby(["RY", "nlayers", "method"]).test_acc
    best = q1.mean().idxmax()
    rows.append({"task": "iris3", "model": f"best quantum: {ANSATZ[best[0]]}, "
                 f"{best[1]} layers, {LABEL[best[2]]}", "features": "encoded",
                 "test acc": pm(q1.get_group(best), 3)})
    q2 = pd.read_csv(RES / "trainability.csv").groupby(
        ["nqubits", "RY", "nlayers", "method"]).test_acc
    best = q2.mean().idxmax()
    rows.append({"task": "versicolor_virginica",
                 "model": f"best quantum: {best[0]} qubits, {ANSATZ[best[1]]}, "
                          f"{best[2]} layers, {LABEL[best[3]]}",
                 "features": "encoded", "test acc": pm(q2.get_group(best), 3)})
    md(table(pd.DataFrame(rows).sort_values(["task", "model"])))
    md("\nThe 'best quantum' rows pick the best configuration after seeing the test "
       "results, so they are optimistic.\n")


def main() -> None:
    FIG.mkdir(exist_ok=True)
    md("# Results summary\n")
    md("Generated by `analyze.py` from `results/*.csv`.\n")
    for step in (supervisor, noise, entanglement, trainability, classical):
        try:
            step()
        except FileNotFoundError as e:
            md(f"_{step.__name__}: missing {e.filename}_\n")
    (RES / "summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
