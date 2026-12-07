"""Variational quantum classifier with a pluggable optimizer back end.

The model follows the variational classifier example in Qibo
(https://github.com/qiboteam/qibo/tree/main/examples/variational_classifier,
Apache-2.0): amplitude-encoded data, layers of single-qubit rotations (RY, or
RX-RZ-RX) interleaved with CZ entanglers, and a quadratic loss on <Z> of the
measured qubits plus a trainable bias.

Changes from the original example:

* ``minimize`` accepts every ``scipy.optimize.minimize`` method, the
  scikit-quant optimizers (``imfil``, ``snobfit``, ``bobyqa``, ``nomad``),
  ``cma`` (CMA-ES) and ``spsa``, all behind one call.
* Every optimizer gets the same budget of cost-function evaluations, enforced
  by the objective wrapper. The wrapper records the cost of every evaluation,
  the incumbent (best parameters so far) at chosen checkpoints, and the time
  spent inside the cost function versus inside the optimizer.
* A vectorised NumPy simulator (``backend="numpy"``, the default) evaluates the
  whole dataset in one matrix product. It is checked against Qibo in
  ``tests/``. ``backend="qibo"`` runs the original per-sample Qibo circuits.
* ``nshots=None`` gives exact expectation values. An integer gives
  shot-sampled estimates (multinomial sampling of the measured qubits).
* ``entangling=False`` removes all CZ gates (entanglement ablation).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

SCIKIT_QUANT_METHODS = {"imfil", "snobfit", "bobyqa", "nomad"}


class _count_imfil_iterations:
    """Counts entries in ImFil's per-iteration history during one run.

    scikit-quant returns ImFil's per-evaluation history, not its iteration
    count. ImFil appends one row to its iteration history after each
    nonlinear iteration (plus one for the starting point), so counting those
    appends recovers ``nit``, even when the run is stopped by the budget.
    """

    def __enter__(self):
        import SQImFil._imfil as core

        self._core, self._orig = core, core.append_history
        self.calls = 0

        def counting(*args, **kwargs):
            self.calls += 1
            return self._orig(*args, **kwargs)

        core.append_history = counting
        return self

    @property
    def iterations(self) -> int:
        return max(self.calls - 1, 0)

    def __exit__(self, *exc):
        self._core.append_history = self._orig
        return False


class BudgetExhausted(Exception):
    """Raised by the objective wrapper when the evaluation budget is used up."""


@dataclass
class TrainingResult:
    method: str
    x: np.ndarray                 # incumbent parameters (lowest observed cost)
    fun: float                    # lowest observed cost
    nfev: int                     # cost-function evaluations used
    nit: int | None               # optimizer iterations, where the method reports them
    wall_time: float              # total training time [s]
    objective_time: float         # time spent evaluating the cost function [s]
    history: np.ndarray           # cost of every evaluation, in order
    checkpoints: dict[int, np.ndarray] = field(default_factory=dict)
    budget_exhausted: bool = False

    @property
    def optimizer_overhead(self) -> float:
        return self.wall_time - self.objective_time


class _Objective:
    """Counts evaluations, enforces the budget, tracks history and incumbent."""

    def __init__(self, fn, budget: int, checkpoints=()):
        self.fn = fn
        self.budget = int(budget)
        self.checkpoints = sorted(int(c) for c in checkpoints)
        self.saved: dict[int, np.ndarray] = {}
        self.history: list[float] = []
        self.best_x: np.ndarray | None = None
        self.best_f = np.inf
        self.time = 0.0

    def __call__(self, x) -> float:
        if len(self.history) >= self.budget:
            raise BudgetExhausted
        x = np.asarray(x, dtype=float).ravel()
        t0 = time.perf_counter()
        f = float(self.fn(x))
        self.time += time.perf_counter() - t0
        self.history.append(f)
        if f < self.best_f:
            self.best_f, self.best_x = f, x.copy()
        n = len(self.history)
        if n in self.checkpoints:
            self.saved[n] = self.best_x.copy()
        return f

    def finalize(self) -> None:
        # Fill checkpoints beyond the last evaluation with the final incumbent,
        # so methods that converge early are compared at every budget.
        for c in self.checkpoints:
            if c not in self.saved and self.best_x is not None:
                self.saved[c] = self.best_x.copy()


# --- gates -----------------------------------------------------------------

def _rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


_GATES = {"RX": _rx, "RY": _ry, "RZ": _rz}


class QuantumClassifier:
    def __init__(self, nclasses, nqubits, nlayers, RY=True, entangling=True,
                 backend="numpy"):
        """
        Args:
            nclasses: number of classes to classify.
            nqubits: number of qubits (> 1). Data are amplitude-encoded into
                2**nqubits amplitudes.
            nlayers: number of variational layers.
            RY: True for RY rotations, False for RX-RZ-RX rotations.
            entangling: False removes all CZ gates (ablation study).
            backend: "numpy" (vectorised, default) or "qibo" (original
                per-sample circuits).
        """
        if nqubits <= 1:
            raise ValueError("nqubits must be larger than 1")
        self.nclasses = nclasses
        self.nqubits = nqubits
        self.nlayers = nlayers
        self.RY = RY
        self.entangling = entangling
        self.backend = backend
        self.measured_qubits = int(np.ceil(np.log2(nclasses)))
        self._ops = self._build_ops()
        self.nangles = sum(1 for op in self._ops if op[0] != "CZ")
        self.nparams = self.measured_qubits + self.nangles

        # Sign of <Z> on each measured qubit for each measured outcome, in the
        # original example's convention: prediction[k] uses the k-th least
        # significant bit of the outcome (qubit 0 is the most significant).
        m = self.measured_qubits
        self._zsign = np.array(
            [[1 - 2 * ((c >> k) & 1) for k in range(m)] for c in range(2 ** m)],
            dtype=float)
        self._qibo_circuit = None

    # --- circuit structure -------------------------------------------------

    def _rotations(self):
        names = ("RY",) if self.RY else ("RX", "RZ", "RX")
        return [(g, q) for q in range(self.nqubits) for g in names]

    def _cz1(self):
        return [("CZ", (q, q + 1)) for q in range(0, self.nqubits - 1, 2)]

    def _cz2(self):
        return ([("CZ", (q, q + 1)) for q in range(1, self.nqubits - 1, 2)]
                + [("CZ", (0, self.nqubits - 1))])

    def _build_ops(self):
        ops = []
        for _ in range(self.nlayers):
            ops += self._rotations()
            if self.entangling:
                ops += self._cz1()
            ops += self._rotations()
            if self.entangling:
                ops += self._cz2()
        ops += self._rotations()
        return ops

    def initial_parameters(self, rng: np.random.Generator) -> np.ndarray:
        """Angles uniform in [0, 2*pi), biases zero (as in the original example)."""
        theta = 2 * np.pi * rng.random(self.nparams)
        theta[: self.measured_qubits] = 0.0
        return theta

    def bounds(self, bias_bound=2.0) -> np.ndarray:
        """Box for optimizers that need one: biases in [-2, 2], angles in [0, 2*pi]."""
        lo = np.r_[np.full(self.measured_qubits, -bias_bound), np.zeros(self.nangles)]
        hi = np.r_[np.full(self.measured_qubits, bias_bound),
                   np.full(self.nangles, 2 * np.pi)]
        return np.column_stack([lo, hi])

    # --- simulation ----------------------------------------------------------

    def unitary(self, angles) -> np.ndarray:
        """Circuit unitary U (2**n x 2**n), built by propagating the basis."""
        n = self.nqubits
        dim = 2 ** n
        psi = np.eye(dim, dtype=complex).reshape((dim,) + (2,) * n)
        it = iter(angles)
        for name, q in self._ops:
            if name == "CZ":
                a, b = q
                idx = [slice(None)] * (n + 1)
                idx[a + 1], idx[b + 1] = 1, 1
                psi[tuple(idx)] *= -1
            else:
                g = _GATES[name](next(it))
                psi = np.moveaxis(np.tensordot(g, psi, axes=([1], [q + 1])), 0, q + 1)
        # Row j of psi is U|j>, so U = psi.reshape(dim, dim).T
        return psi.reshape(dim, dim).T

    def outcome_probabilities(self, theta, data) -> np.ndarray:
        """P(outcome of the measured qubits) for each sample, shape (N, 2**m)."""
        angles = np.asarray(theta)[self.measured_qubits:]
        states = np.asarray(data, dtype=complex) @ self.unitary(angles).T
        probs = np.abs(states) ** 2
        m, n = self.measured_qubits, self.nqubits
        return probs.reshape(len(probs), 2 ** m, 2 ** (n - m)).sum(axis=2)

    def predict(self, theta, data, nshots=None, rng=None) -> np.ndarray:
        """<Z> estimates of the measured qubits plus bias, shape (N, m)."""
        theta = np.asarray(theta)
        if self.backend == "qibo":
            return self._predict_qibo(theta, data, nshots or 10000)
        p = self.outcome_probabilities(theta, data)
        if nshots is not None:
            rng = rng if rng is not None else np.random.default_rng()
            p = rng.multinomial(int(nshots), np.clip(p, 0, None) /
                                p.sum(axis=1, keepdims=True)) / nshots
        return p @ self._zsign + theta[: self.measured_qubits]

    def _predict_qibo(self, theta, data, nshots):
        from qibo import Circuit, gates

        if self._qibo_circuit is None:
            c = Circuit(self.nqubits)
            for name, q in self._ops:
                c.add(gates.CZ(*q) if name == "CZ" else getattr(gates, name)(q, theta=0))
            c.add(gates.M(*range(self.measured_qubits)))
            self._qibo_circuit = c
        self._qibo_circuit.set_parameters(theta[self.measured_qubits:])
        out = np.zeros((len(data), self.measured_qubits))
        for i, ket in enumerate(data):
            freq = self._qibo_circuit(np.asarray(ket, dtype=complex),
                                      nshots=nshots).frequencies(binary=False)
            counts = np.array([freq.get(c, 0) for c in range(2 ** self.measured_qubits)])
            out[i] = counts / nshots @ self._zsign
        return out + theta[: self.measured_qubits]

    # --- loss, training, evaluation -----------------------------------------

    @staticmethod
    def square_loss(labels, predictions) -> float:
        labels, predictions = np.asarray(labels), np.asarray(predictions)
        return float(np.mean(np.sum((labels - predictions) ** 2, axis=1)))

    def cost_function(self, theta, data, labels, nshots=None, rng=None) -> float:
        return self.square_loss(labels, self.predict(theta, data, nshots, rng))

    def accuracy(self, theta, data, labels, nshots=None, rng=None) -> float:
        """Fraction of samples whose predicted signs match the label signs."""
        pred = np.sign(self.predict(theta, data, nshots, rng))
        return float(np.mean(np.all(pred == np.sign(labels), axis=1)))

    def minimize(self, init_theta, data, labels, nshots=None, method="cobyla",
                 budget=2000, seed=None, checkpoints=(), options=None) -> TrainingResult:
        """Train the classifier.

        Args:
            init_theta: initial parameters (biases first, then angles).
            data, labels: training kets and +-1 labels per measured qubit.
            nshots: shots per circuit evaluation, or None for exact values.
            method: any scipy.optimize.minimize method, a scikit-quant method
                ("imfil", "snobfit", "bobyqa", "nomad"), "imfil-restart"
                (ImFil restarted from its incumbent until the budget is spent),
                "cma" or "spsa".
            budget: maximum number of cost-function evaluations.
            seed: seeds the shot noise and any stochastic optimizer.
            checkpoints: evaluation counts at which to store the incumbent.
            options: extra options passed to the optimizer.
        """
        rng = np.random.default_rng(seed)
        noise_rng = np.random.default_rng(rng.integers(2 ** 63))
        opt_seed = int(rng.integers(2 ** 31))
        obj = _Objective(lambda x: self.cost_function(x, data, labels, nshots, noise_rng),
                         budget, checkpoints)
        x0 = np.asarray(init_theta, dtype=float)
        options = dict(options or {})
        key = method.lower()
        nit = None
        exhausted = False
        es = None
        spsa_state = {"iterations": 0}

        t0 = time.perf_counter()
        try:
            if key in SCIKIT_QUANT_METHODS or key == "imfil-restart":
                from skquant.opt import minimize as skq_minimize

                np.random.seed(opt_seed)  # SnobFit draws from the global RNG
                if key == "imfil-restart":
                    # ImFil stops on its own once its stencil shrinks below
                    # tolerance, often with most of the budget unused. Restart
                    # it from the incumbent (with a fresh stencil) until the
                    # budget is spent.
                    nit = 0
                    while len(obj.history) < budget:
                        start = obj.best_x if obj.best_x is not None else x0
                        with _count_imfil_iterations() as counter:
                            try:
                                skq_minimize(obj, start, self.bounds(),
                                             budget - len(obj.history),
                                             method="imfil", **options)
                            finally:
                                nit += counter.iterations
                elif key == "imfil":
                    with _count_imfil_iterations() as counter:
                        try:
                            skq_minimize(obj, x0, self.bounds(), budget, method=key,
                                         **options)
                        finally:
                            nit = counter.iterations
                else:
                    skq_minimize(obj, x0, self.bounds(), budget, method=key, **options)
            elif key == "cma":
                import cma

                sigma0 = options.pop("sigma0", 0.5)
                es = cma.CMAEvolutionStrategy(
                    x0, sigma0, {"maxfevals": budget, "seed": opt_seed,
                                 "verbose": -9, **options})
                es.optimize(obj)
            elif key == "spsa":
                from optimizers import spsa

                spsa(obj, x0, budget, np.random.default_rng(opt_seed),
                     state=spsa_state, **options)
            else:
                from scipy.optimize import minimize as sp_minimize

                limits = {"cobyla": {"maxiter": budget},
                          "nelder-mead": {"maxfev": budget},
                          "powell": {"maxfev": budget}}.get(key, {"maxiter": budget})
                res = sp_minimize(obj, x0, method=method, options={**limits, **options})
                nit = getattr(res, "nit", None)
        except BudgetExhausted:
            exhausted = True
        wall = time.perf_counter() - t0
        if key == "cobyla":
            # COBYLA evaluates the objective exactly once per iteration.
            nit = len(obj.history)
        elif key == "cma" and es is not None:
            nit = es.countiter
        elif key == "spsa":
            nit = spsa_state["iterations"]
        obj.finalize()

        return TrainingResult(
            method=key, x=obj.best_x, fun=obj.best_f, nfev=len(obj.history),
            nit=None if nit is None else int(nit), wall_time=wall,
            objective_time=obj.time, history=np.array(obj.history),
            checkpoints=obj.saved, budget_exhausted=exhausted)


# Original class name (with its typo), kept for compatibility with the example.
QuantumClassifer = QuantumClassifier
