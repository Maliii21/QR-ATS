import numpy as np
import pytest
import torch
import yaml

from src.baselines import METHODS, build_model, method_spec
from src.calibration import (
    INIT_BIAS,
    Standardizer,
    calibrated_log_probs,
    condition_weights,
    count_parameters,
    logit_summary,
    temperature_from_score,
)
from src.contracts import CORRUPTION_TO_FAMILY
from src.train_calibrators import (
    Part,
    fold_masks,
    permutation,
    train_adam,
    weighted_nll,
)

CFG = yaml.safe_load(open("configs/calibration.yaml"))
FOLDS = yaml.safe_load(open("configs/folds.yaml"))


def test_parameter_counts_match_methodology():
    expected = {"B0": 0, "B1": 1, "B2": 1, "B3": 811, "B4": 812, "A1": 817, "A2": 818, "A3": 481, "QRATS": 818}
    for method, n in expected.items():
        assert count_parameters(build_model(method_spec(method, CFG))) == n, method


def test_logit_summary_values():
    z = torch.tensor([[2.0, 0.0, 1.0] + [0.0] * 7])
    l = logit_summary(z)
    assert l.shape == (1, 13)
    assert torch.allclose(l[0, :3], torch.tensor([2.0, 1.0, 0.0]) - z.mean())
    assert l[0, 10] == pytest.approx(1.0)
    p = torch.softmax(z, 1)
    assert l[0, 11] == pytest.approx(float(p.max()))
    assert l[0, 12] == pytest.approx(float(-(p * p.log()).sum()), rel=1e-5)


def test_initial_temperature_is_one_and_bounded():
    assert float(temperature_from_score(torch.tensor(INIT_BIAS))) == pytest.approx(1.0, abs=1e-6)
    assert float(temperature_from_score(torch.tensor(-1e4))) == pytest.approx(0.1)
    assert float(temperature_from_score(torch.tensor(1e4))) == pytest.approx(10.0)
    l, q = torch.randn(7, 13), torch.randn(7, 6)
    for method in METHODS:
        t, d = build_model(method_spec(method, CFG))(l, q)
        assert torch.allclose(t, torch.ones(7), atol=1e-6), method
        assert torch.allclose(d, torch.zeros(7)), method


def test_positive_temperature_preserves_argmax_and_normalises():
    torch.manual_seed(0)
    z = torch.randn(256, 10) * 5
    model = build_model(method_spec("QRATS", CFG))
    for p in model.parameters():
        torch.nn.init.normal_(p, std=2.0)
    t, d = model(torch.randn(256, 13), torch.randn(256, 6))
    assert (t > 0).all() and (t >= 0.1).all() and (t <= 10).all()
    assert (d.abs() <= 2.0).all()
    logp = calibrated_log_probs(z, t)
    assert torch.allclose(logp.exp().sum(1), torch.ones(256), atol=1e-5)
    assert torch.equal(logp.argmax(1), z.argmax(1))


def test_standardizer_fit_only_floor_and_clip():
    x = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]])
    s = Standardizer().fit(x)
    assert s.scale[1] == 1.0
    out = s.transform(np.array([[1000.0, 5.0]]))
    assert out[0, 0] == 5.0 and out[0, 1] == 0.0
    assert Standardizer.from_dict(s.to_dict()).transform(x).tolist() == s.transform(x).tolist()


def test_condition_weights():
    types = ["clean"] * 10 + ["gaussian_noise"] * 5 + ["shot_noise"] * 5 + ["fog"] * 10
    fams = [CORRUPTION_TO_FAMILY[t] for t in types]
    sev = [0] * 10 + [1, 2, 3, 4, 5] * 4
    w = condition_weights(types, fams, sev, 0.2)
    assert w.sum() == pytest.approx(1)
    assert w[:10].sum() == pytest.approx(0.2)
    assert w[10:20].sum() == pytest.approx(0.4)  # noise family
    assert w[20:].sum() == pytest.approx(0.4)    # weather family
    assert w[10:15].sum() == pytest.approx(w[15:20].sum())


def _toy_data():
    rows = {k: [] for k in ("source_ids", "splits", "labels", "corruption_types", "families", "severities")}
    i = 0
    for split, n in (("calibrator_fit", 8), ("calibrator_dev", 4)):
        for _ in range(n):
            sid = f"train:{i:05d}"
            i += 1
            for t, f in CORRUPTION_TO_FAMILY.items():
                rows["source_ids"].append(sid)
                rows["splits"].append(split)
                rows["labels"].append(i % 10)
                rows["corruption_types"].append(t)
                rows["families"].append(f)
                rows["severities"].append(0 if t == "clean" else 1 + i % 5)
    return {k: np.array(v) for k, v in rows.items()}


@pytest.mark.parametrize("fold", list(FOLDS["folds"]))
def test_fold_masks_exclude_held_out_family(fold):
    data = _toy_data()
    fit, dev = fold_masks(data, fold, FOLDS)
    assert fold not in set(data["families"][fit]) | set(data["families"][dev])
    assert set(data["splits"][fit]) == {"calibrator_fit"}
    assert set(data["splits"][dev]) == {"calibrator_dev"}
    assert "clean" in set(data["families"][fit])


def test_permutation_registered_and_partition_specific():
    a = permutation(50, "noise", "calibrator_fit", 7351)
    assert np.array_equal(a, permutation(50, "noise", "calibrator_fit", 7351))
    assert not np.array_equal(a, permutation(50, "noise", "calibrator_dev", 7351))
    assert sorted(a.tolist()) == list(range(50))


def _part(n, scale, seed):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    z = torch.randn(n, 10, generator=g)
    z[torch.arange(n), y] += 3.0
    z = z * scale  # overconfident logits: TS should learn T > 1
    l = logit_summary(z)
    l = (l - l.mean(0)) / (l.std(0) + 1e-6)
    q = torch.randn(n, 6, generator=g)
    return Part(z=z, l=l, q=q, q_shuf=q[torch.randperm(n, generator=g)], y=y,
                w=torch.full((n,), 1.0 / n), clean=torch.ones(n, dtype=torch.bool))


def test_smoke_training_reduces_dev_nll():
    fit, dev = _part(2000, 4.0, 0), _part(500, 4.0, 1)
    torch.manual_seed(0)
    model = build_model(method_spec("A3", CFG))
    before = weighted_nll(model, dev, "A3")
    info = train_adam(model, model.base.parameters(), fit, dev, "A3", lr=1e-2, max_epochs=10, patience=3, seed=0)
    assert info["dev_weighted_nll"] < before
    t, _ = model(dev.l, dev.q)
    assert float(t.mean()) > 1.0
