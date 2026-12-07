"""Optimizers not available in SciPy or scikit-quant."""

from __future__ import annotations

import numpy as np


def spsa(fun, x0, budget, rng, a=None, c=0.1, alpha=0.602, gamma=0.101,
         target_step=0.2, calibration_samples=5, state=None):
    """Simultaneous perturbation stochastic approximation (Spall, 1998).

    Two cost evaluations per iteration, whatever the number of parameters.
    Gains follow Spall's recommendations: a_k = a / (k + 1 + A)^alpha,
    c_k = c / (k + 1)^gamma, with A = 10% of the iterations. If ``a`` is not
    given, it is calibrated so the first update moves each parameter by about
    ``target_step`` radians (as in Qiskit's SPSA calibration).

    The caller's objective wrapper tracks the incumbent and stops the run
    when the budget is exhausted. ``state["iterations"]`` (if given) is kept
    up to date, so the iteration count survives that stop.
    """
    state = state if state is not None else {}
    state["iterations"] = 0
    x = np.asarray(x0, dtype=float).copy()
    n_iter = max(1, (budget - 2 * calibration_samples) // 2)
    A = 0.1 * n_iter

    if a is None:
        mags = []
        for _ in range(calibration_samples):
            delta = rng.choice([-1.0, 1.0], size=x.size)
            diff = fun(x + c * delta) - fun(x - c * delta)
            mags.append(abs(diff) / (2 * c))
        g = max(float(np.mean(mags)), 1e-8)
        a = target_step * (A + 1) ** alpha / g

    for k in range(n_iter):
        ak = a / (k + 1 + A) ** alpha
        ck = c / (k + 1) ** gamma
        delta = rng.choice([-1.0, 1.0], size=x.size)
        g = (fun(x + ck * delta) - fun(x - ck * delta)) / (2 * ck) * delta
        x = x - ak * g
        state["iterations"] = k + 1
    return state["iterations"]
