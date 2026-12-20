import numpy as np
import pandas as pd
import pytest

from src.analysis import contribution, macro_by_seed
from src.metrics import (
    accuracy,
    bin_index,
    brier,
    ece,
    log_softmax,
    nll,
    paired_bootstrap,
)


def test_nll_hand_calculated():
    probs = np.array([[0.5, 0.25, 0.25], [0.1, 0.8, 0.1]])
    assert nll(np.log(probs), np.array([0, 1])) == pytest.approx(-(np.log(0.5) + np.log(0.8)) / 2)


def test_log_softmax_is_stable():
    z = np.array([[1000.0, 0.0], [-1000.0, 0.0]])
    out = log_softmax(z)
    assert np.isfinite(out).all()
    assert np.allclose(np.exp(out).sum(1), 1)


def test_brier_and_accuracy():
    probs = np.array([[1.0, 0.0], [0.5, 0.5], [0.2, 0.8]])
    y = np.array([0, 0, 0])
    assert brier(probs, y) == pytest.approx((0 + 0.5 + (0.8 ** 2 + 0.8 ** 2)) / 3)
    assert accuracy(probs, y) == pytest.approx(2 / 3)  # argmax ties -> class 0


def test_ece_hand_calculated():
    # Two examples conf 0.9 (one right, one wrong) in the same bin; two at 0.6 both right.
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.6, 0.4]])
    y = np.array([0, 1, 0, 0])
    expected = 0.5 * abs(0.5 - 0.9) + 0.5 * abs(1.0 - 0.6)
    assert ece(probs, y) == pytest.approx(expected)


def test_bin_edges():
    assert bin_index(np.array([0.0, 1 / 15, 1 / 15 + 1e-9, 1.0])).tolist() == [0, 0, 1, 14]


def test_perfect_calibration_zero_ece():
    probs = np.tile([[1.0, 0.0]], (10, 1))
    assert ece(probs, np.zeros(10, int)) == 0.0


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    c = rng.normal(0.05, 0.1, 5000)
    est, lo, hi, reps = paired_bootstrap(c, n_boot=300, seed=1)
    assert lo < est < hi and lo > 0 and len(reps) == 300
    est0, lo0, hi0, _ = paired_bootstrap(rng.normal(0, 0.1, 5000), n_boot=300, seed=1)
    assert lo0 < 0 < hi0


def test_contribution_matches_macro_aggregation():
    """The bootstrap statistic must equal the table's macro Delta NLL."""
    rng = np.random.default_rng(3)
    ids = np.array([f"test:{i:05d}" for i in range(20)])
    fam_types = {"noise": ["a", "b", "c"], "blur": ["d", "e", "f", "g"],
                 "weather": ["h", "i", "j", "k"], "digital": ["l", "m", "n", "o"]}
    losses, rows = {}, []
    for seed in (1, 2):
        for fam, types in fam_types.items():
            conds = ["clean|0"] + [f"{t}|{s}" for t in types for s in range(1, 6)]
            d = {"conditions": np.array(conds), "source_ids": ids}
            for method in ("B4", "QRATS"):
                arr = rng.random((len(conds), 20))
                d[method] = arr
                for k, c in enumerate(conds):
                    t, s = c.split("|")
                    rows.append({"model_seed": seed, "method": method, "family": "clean" if t == "clean" else fam,
                                 "corruption_type": t, "severity": int(s),
                                 "condition_kind": "clean" if t == "clean" else "held_out",
                                 "nll": arr[k].mean()})
            losses[(seed, fam)] = d
    df = pd.DataFrame(rows)
    macro = macro_by_seed(df, "nll").pivot(index="model_seed", columns="method", values="nll")
    expected = float((macro["B4"] - macro["QRATS"]).mean())
    assert contribution(losses, "B4").mean() == pytest.approx(expected)
    clean = df[df.condition_kind == "clean"].groupby(["model_seed", "method"]).nll.mean().unstack()
    assert contribution(losses, "B4", kind="clean").mean() == pytest.approx(float((clean.B4 - clean.QRATS).mean()))
