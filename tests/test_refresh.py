"""Week 6 step 2: scorer bank / calibration data in MemoryModule, and scorer refresh after an ACCEPTED update.
Synthetic data and a tiny MLP; the incremental update and the gate are replaced by stubs so the test is about the wiring."""
import copy

import numpy as np
import pytest
import torch
import torch.nn as nn

import pipeline as pl
import scorers


class Tiny(nn.Module):
    def __init__(self, n_cls=3):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(1500, 16), nn.ReLU())
        self.head = nn.Linear(16, n_cls)

    def forward(self, x):
        return self.head(self.backbone(x))


def _blob(proto, n, rng):
    return np.clip(proto + rng.normal(0, 8, (n, 1500)), 0, 255).astype(np.uint8)


def _known(protos, n, n_cls, rng):
    y = rng.integers(0, n_cls, n).astype(np.int64)
    X = np.clip(protos[y] + rng.normal(0, 8, (n, 1500)), 0, 255).astype(np.uint8)
    return X, y


def _setup(bank_cap=5000, n_cls=3):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    protos = rng.integers(0, 256, (n_cls + 2, 1500)).astype(float)       # last two prototypes = two future "new classes"
    Xtr, ytr = _known(protos, 1500, n_cls, rng)
    Xva, yva = _known(protos, 900, n_cls, rng)
    Xte, _ = _known(protos, 600, n_cls, rng)
    m = Tiny(n_cls)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    xt, yt = torch.from_numpy(Xtr).float() / 255, torch.from_numpy(ytr)
    for _ in range(100):
        opt.zero_grad()
        nn.functional.cross_entropy(m(xt), yt).backward()
        opt.step()
    m.eval()
    memory = pl.MemoryModule.build((Xtr, ytr), (Xva, yva), ild_min_per_class=5, vd_min_per_class=5,
                                   seed=42, bank_cap=bank_cap)
    return m, memory, protos, rng, Xtr, ytr, Xva, Xte


@pytest.fixture(autouse=True)
def _reset_active_scorer():
    yield
    pl.set_active_scorer("softmax")


def _patch_update_and_gate(monkeypatch, accept):
    def fake_update(model, X_tr, ild1, new_label, cfg, seed=0):
        mu = copy.deepcopy(model)
        mu.head = pl.extend_head(mu.head)
        with torch.no_grad():                                    # emulate the light backbone fine-tune
            for p in mu.backbone.parameters():
                p.add_(1e-3 * torch.randn_like(p))
        return mu

    def fake_gate(model_old, model_new, vd1, vd_new=None, **kw):
        return pl.GateResult(accept=accept, forgetting={}, max_forgetting=0.0, worst_class=None,
                             avg_old=1.0, avg_new=1.0, avg_drop=0.0)

    monkeypatch.setattr(pl, "incremental_update", fake_update)
    monkeypatch.setattr(pl, "gate", fake_gate)
    monkeypatch.setattr(pl, "print_gate", lambda *a, **k: None)


def test_memory_bank_gives_same_scorer_as_raw_train():
    """The capped bank + full validation kept in memory must reproduce the scorer fitted on raw train / validation."""
    m, memory, _, _, Xtr, ytr, Xva, Xte = _setup(bank_cap=200)
    assert (np.bincount(memory.bank_y) <= 200).all() and len(memory.cal_y) == len(Xva)
    h_raw = scorers.HybridScorer(bank_cap=200).fit(m, Xtr, ytr, Xva)
    h_mem = scorers.HybridScorer(bank_cap=200).fit(m, memory.bank_X, memory.bank_y, memory.cal_X)
    assert h_raw.alpha == h_mem.alpha and h_raw.t_soft == h_mem.t_soft
    fl_raw = scorers.make_detect_unknown_hybrid(h_raw)(m, Xte, None)[2]
    fl_mem = scorers.make_detect_unknown_hybrid(h_mem)(m, Xte, None)[2]
    assert np.array_equal(fl_raw, fl_mem)


def test_commit_adds_bank_and_calibration_rows():
    m, memory, protos, rng, *_ = _setup()
    n_bank, n_cal = len(memory.bank_y), len(memory.cal_y)
    X_tr, vd_new = memory.split_new_class(_blob(protos[3], 120, rng), 3)
    memory.commit_new_class(X_tr, vd_new, 3)
    assert (memory.bank_y == 3).sum() == len(X_tr) and len(memory.bank_y) == n_bank + len(X_tr)
    assert (memory.cal_y == 3).sum() == len(vd_new[0]) and len(memory.cal_y) == n_cal + len(vd_new[0])


def test_two_consecutive_accepted_classes_get_own_entries(monkeypatch):
    m, memory, protos, rng, _, _, _, Xte = _setup()
    h = scorers.HybridScorer().fit(m, memory.bank_X, memory.bank_y, memory.cal_X)
    pl.set_active_scorer("hybrid", h)
    _patch_update_and_gate(monkeypatch, accept=True)
    names = ["BENIGN", "A", "B"]
    cfg = pl.UpdateConfig()

    m1, _, ok1 = pl.learn_candidate(m, memory, _blob(protos[3], 120, rng), names, cfg, "U1", scorer=h)
    assert ok1 and len(h.thr) == 4 and set(h.knn.bank) == {0, 1, 2, 3}
    m2, _, ok2 = pl.learn_candidate(m1, memory, _blob(protos[4], 120, rng), names, cfg, "U2", scorer=h)
    assert ok2 and len(h.thr) == 5 and set(h.knn.bank) == {0, 1, 2, 3, 4}
    assert names == ["BENIGN", "A", "B", "U1", "U2"]
    assert all(len(h.knn.bank[c]) > 0 for c in (0, 1, 2))          # old classes are not lost
    pl.detect_unknown(m2, Xte, None)                               # the stale-scorer guard does not fire


def test_rejected_candidate_leaves_scorer_and_memory_untouched(monkeypatch):
    m, memory, protos, rng, *_ = _setup()
    h = scorers.HybridScorer().fit(m, memory.bank_X, memory.bank_y, memory.cal_X)
    thr_before, n_bank, n_cal = h.thr.copy(), len(memory.bank_y), len(memory.cal_y)
    _patch_update_and_gate(monkeypatch, accept=False)
    names = ["BENIGN", "A", "B"]
    out, _, ok = pl.learn_candidate(m, memory, _blob(protos[3], 120, rng), names, pl.UpdateConfig(), "U1", scorer=h)
    assert not ok and out is m and names == ["BENIGN", "A", "B"]
    assert len(h.thr) == 3 and np.array_equal(h.thr, thr_before)
    assert len(memory.bank_y) == n_bank and len(memory.cal_y) == n_cal


def test_accept_without_scorer_still_works(monkeypatch):
    m, memory, protos, rng, *_ = _setup()
    _patch_update_and_gate(monkeypatch, accept=True)
    _, _, ok = pl.learn_candidate(m, memory, _blob(protos[3], 120, rng), ["BENIGN", "A", "B"], pl.UpdateConfig(), "U1")
    assert ok


def test_stale_scorer_is_refused_after_head_grows():
    m, memory, _, _, _, _, _, Xte = _setup()
    h = scorers.HybridScorer().fit(m, memory.bank_X, memory.bank_y, memory.cal_X)
    grown = copy.deepcopy(m)
    grown.head = pl.extend_head(grown.head)
    pl.set_active_scorer("hybrid", h)
    with pytest.raises(RuntimeError):
        pl.detect_unknown(grown, Xte, None)
