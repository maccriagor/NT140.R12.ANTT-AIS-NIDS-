"""Strict gate (new-class accuracy floor), new-class holdout size and the min-samples stop.
Pure logic: the models are stubs, so no training and no data are needed."""
from types import SimpleNamespace

import numpy as np
import pytest

import pipeline as pl

N_OLD = 11
OLD_SIZES = [117] * 10 + [119]                 # 1,289 old-class validation rows in total


def _fake_model(accs, n_out):
    return SimpleNamespace(accs=accs, head=SimpleNamespace(out_features=n_out))


@pytest.fixture(autouse=True)
def _stub_accuracy(monkeypatch):
    def fake_per_class_accuracy(model, vd):
        return {int(c): model.accs[int(c)] for c in np.unique(vd[1]) if int(c) in model.accs}
    monkeypatch.setattr(pl, "per_class_accuracy", fake_per_class_accuracy)


def _vd1():
    y = np.repeat(np.arange(N_OLD), OLD_SIZES).astype(np.int64)
    return np.zeros((len(y), 1), dtype=np.uint8), y


def _vd_new(n, label=N_OLD):
    return np.zeros((n, 1), dtype=np.uint8), np.full(n, label, dtype=np.int64)


def _models(new_acc, old_new=0.99):
    old = _fake_model({c: 0.99 for c in range(N_OLD)}, N_OLD)
    new = _fake_model({**{c: old_new for c in range(N_OLD)}, N_OLD: new_acc}, N_OLD + 1)
    return old, new


def test_strict_rejects_new_class_at_zero_percent_with_old_at_99():
    old, new = _models(new_acc=0.0)
    res = pl.gate(old, new, _vd1(), _vd_new(20), min_support=30, gate_mode="strict")
    assert not res.accept
    assert "new_class_acc" in res.reason and res.new_class_acc == 0.0
    assert res.support[N_OLD] == 20                       # new class now has its support recorded
    assert res.avg_old == pytest.approx(0.99) and res.gate_mode == "strict" and res.min_new_acc == 0.50


def test_standard_mode_skips_a_new_class_below_min_support():
    """Documents the hole the strict mode closes: 20 validation rows < min_support 30, so the 0% class is never counted."""
    old, new = _models(new_acc=0.0)
    assert pl.gate(old, new, _vd1(), _vd_new(20), min_support=30, gate_mode="standard").accept
    assert not pl.gate(old, new, _vd1(), _vd_new(20), min_support=20, gate_mode="standard").accept


def test_strict_accepts_a_good_new_class():
    old, new = _models(new_acc=0.80)
    assert pl.gate(old, new, _vd1(), _vd_new(50), min_support=30, gate_mode="strict").accept


@pytest.mark.parametrize("acc,expected", [(0.50, True), (0.49, False)])
def test_strict_floor_is_inclusive(acc, expected):
    old, new = _models(new_acc=acc)
    assert pl.gate(old, new, _vd1(), _vd_new(50), min_support=30, gate_mode="strict").accept is expected


def test_strict_rejects_forgetting_of_an_old_class():
    old, new = _models(new_acc=0.90)
    new.accs[3] = 0.50                                    # class 3 drops by 0.49
    res = pl.gate(old, new, _vd1(), _vd_new(50), min_support=30, gate_mode="strict")
    assert not res.accept and res.worst_class == 3


def test_unknown_gate_mode_is_refused():
    old, new = _models(new_acc=0.9)
    with pytest.raises(ValueError):
        pl.gate(old, new, _vd1(), _vd_new(50), gate_mode="loose")


@pytest.mark.parametrize("n,n_val", [(320, 64), (250, 50), (100, 50), (54, 27)])
def test_new_class_holdout_size(n, n_val):
    mem = pl.MemoryModule(np.zeros((1, 1), np.uint8), np.zeros(1, np.int64), np.zeros((1, 1), np.uint8), np.zeros(1, np.int64),
                          vd_new_frac=0.20, vd_new_min=50)
    X_tr, vd = mem.split_new_class(np.zeros((n, 1), np.uint8), new_label=11)
    assert len(vd[0]) == n_val and len(X_tr) == n - n_val


@pytest.mark.parametrize("n_collected,learns", [(99, False), (100, True)])
def test_run_episode_stops_below_min_samples(monkeypatch, n_collected, learns):
    calls = []

    def fake_detect(m, x, t, temperature=1.0):
        n = len(x)
        flags = np.zeros(n, dtype=bool)
        flags[10:10 + n_collected] = True                 # one long run, so the run-of-4 rule keeps all of it
        return np.full(n, 0.5, dtype=np.float32), np.zeros(n, dtype=np.int64), flags

    def fake_learn(model, memory, X_new, class_names, cfg, name, **kw):
        calls.append(len(X_new))
        return model, "gate-result", False

    monkeypatch.setattr(pl, "detect_unknown", fake_detect)
    monkeypatch.setattr(pl, "learn_candidate", fake_learn)
    X = np.zeros((300, 1500), dtype=np.uint8)
    _, log = pl.run_episode(None, None, X, 0.9, ["BENIGN", "A"], pl.UpdateConfig(), min_run=4, min_samples=100)
    assert bool(calls) == learns
    if not learns:
        assert log.gate is None and not log.accepted
        assert "too few collected packets, nothing learned" in log.notes
