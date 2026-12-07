"""Checks of the vectorised simulator against Qibo and of the training harness.

Run with:  python -m pytest tests/ -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import load_task  # noqa: E402
from qclassifier import QuantumClassifier  # noqa: E402


def qibo_probabilities(qc: QuantumClassifier, theta, kets):
    """Exact measured-qubit probabilities from Qibo's state-vector simulator."""
    from qibo import Circuit, gates

    c = Circuit(qc.nqubits)
    for name, q in qc._ops:
        c.add(gates.CZ(*q) if name == "CZ" else getattr(gates, name)(q, theta=0))
    c.set_parameters(theta[qc.measured_qubits:])
    out = []
    for ket in kets:
        state = np.asarray(c(np.asarray(ket, dtype=complex)).state())
        probs = np.abs(state) ** 2
        m, n = qc.measured_qubits, qc.nqubits
        out.append(probs.reshape(2 ** m, 2 ** (n - m)).sum(axis=1))
    return np.array(out)


@pytest.mark.parametrize("nqubits,nlayers,RY,entangling", [
    (2, 1, True, True), (2, 3, False, True), (3, 2, True, True),
    (4, 2, False, True), (4, 1, True, False),
])
def test_matches_qibo(nqubits, nlayers, RY, entangling):
    pytest.importorskip("qibo")
    import qibo
    qibo.set_backend("numpy")
    rng = np.random.default_rng(1)
    qc = QuantumClassifier(3, nqubits, nlayers, RY=RY, entangling=entangling)
    theta = qc.initial_parameters(rng)
    kets = load_task("iris3", nqubits, seed=0)["train"]["kets"][:10]
    np.testing.assert_allclose(qc.outcome_probabilities(theta, kets),
                               qibo_probabilities(qc, theta, kets), atol=1e-6)


def test_parameter_count_matches_original():
    # Original example: RY -> 2*n*L + n angles, RxRzRx -> 6*n*L + 3*n angles.
    for n, L in [(2, 1), (4, 5)]:
        assert QuantumClassifier(3, n, L, RY=True).nangles == 2 * n * L + n
        assert QuantumClassifier(3, n, L, RY=False).nangles == 6 * n * L + 3 * n


def test_shot_noise_is_unbiased():
    qc = QuantumClassifier(3, 2, 2)
    theta = qc.initial_parameters(np.random.default_rng(0))
    kets = load_task("iris3", 2, seed=0)["train"]["kets"][:5]
    exact = qc.predict(theta, kets)
    rng = np.random.default_rng(0)
    sampled = np.mean([qc.predict(theta, kets, nshots=1000, rng=rng)
                       for _ in range(400)], axis=0)
    np.testing.assert_allclose(sampled, exact, atol=5e-3)


@pytest.mark.parametrize("method", ["cobyla", "nelder-mead", "powell", "imfil",
                                    "bobyqa", "cma", "spsa"])
def test_budget_enforced_and_training_improves(method):
    d = load_task("iris3", 2, seed=0)
    qc = QuantumClassifier(3, 2, 1)
    x0 = qc.initial_parameters(np.random.default_rng(0))
    f0 = qc.cost_function(x0, d["train"]["kets"], d["train"]["labels"])
    res = qc.minimize(x0, d["train"]["kets"], d["train"]["labels"],
                      method=method, budget=150, seed=0, checkpoints=(50, 150))
    assert res.nfev <= 150
    assert res.fun <= f0
    assert set(res.checkpoints) == {50, 150}
