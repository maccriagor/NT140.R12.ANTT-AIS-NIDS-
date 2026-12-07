"""Global Mahalanobis scorer (FeatureScorer kind='maha'): behaviour, agreement with diagnostic.py, memory-bank equivalence, refresh."""
import copy

import numpy as np
import pytest
import torch
import torch.nn as nn

import diagnostic as dg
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


def _setup(n_cls=3):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    protos = rng.integers(0, 256, (n_cls + 1, 1500)).astype(float)       # the last prototype is a future new class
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
    return m, protos, rng, Xtr, ytr, Xva, yva, Xte


@pytest.mark.parametrize("mode", ["pooled", "per_class"])
def test_known_false_unknown_near_target_and_far_rows_flagged(mode):
    m, protos, rng, Xtr, ytr, Xva, _, Xte = _setup()
    fs = scorers.FeatureScorer("maha", thr_mode=mode, min_val=30).fit(m, Xtr, ytr, Xva)
    conf, pred, fl = scorers.make_detect_unknown(fs)(m, Xte, None)
    assert conf.shape == pred.shape == fl.shape == (len(Xte),)
    assert fl.mean() < 0.12                                           # target is 0.05
    Xu = rng.integers(0, 256, (500, 1500)).astype(np.uint8)
    assert scorers.make_detect_unknown(fs)(m, Xu, None)[2].mean() > 0.5


def test_threshold_modes():
    m, _, _, Xtr, ytr, Xva, _, _ = _setup()
    pooled = scorers.FeatureScorer("maha", thr_mode="pooled").fit(m, Xtr, ytr, Xva)
    assert np.allclose(pooled.thr, pooled.pooled)
    small = scorers.FeatureScorer("maha", thr_mode="per_class", min_val=10**9).fit(m, Xtr, ytr, Xva)
    assert np.allclose(small.thr, small.pooled)


def test_scores_match_diagnostic_definition():
    """Same statistic as Week 3's Mahalanobis column: global, raw features, shrink 0.01, nearest class mean."""
    m, _, _, Xtr, ytr, Xva, _, Xte = _setup()
    fs = scorers.FeatureScorer("maha").fit(m, Xtr, ytr, Xva)
    F_tr, _ = dg.get_outputs(m, Xtr)
    F_te, _ = dg.get_outputs(m, Xte)
    mus, P = dg.fit_maha(F_tr, ytr, 3)
    ref = dg.s_maha(F_te, mus, P).numpy()
    s, _ = fs.score(m, Xte)
    np.testing.assert_allclose(s, ref, rtol=1e-5)


def test_capped_memory_bank_gives_same_scorer_as_raw_train():
    m, _, _, Xtr, ytr, Xva, yva, Xte = _setup()
    memory = pl.MemoryModule.build((Xtr, ytr), (Xva, yva), ild_min_per_class=5, vd_min_per_class=5, seed=42, bank_cap=200)
    assert (np.bincount(memory.bank_y) <= 200).all()
    a = scorers.FeatureScorer("maha", bank_cap=200).fit(m, Xtr, ytr, Xva)
    b = scorers.FeatureScorer("maha", bank_cap=200).fit(m, memory.bank_X, memory.bank_y, memory.cal_X)
    assert np.isclose(a.pooled, b.pooled, rtol=1e-10)
    np.testing.assert_allclose(a.score(m, Xte)[0], b.score(m, Xte)[0], rtol=1e-10)


def test_refresh_after_the_head_grows_adds_the_new_class():
    m, protos, rng, Xtr, ytr, Xva, _, _ = _setup()
    fs = scorers.FeatureScorer("maha").fit(m, Xtr, ytr, Xva)
    assert len(fs.thr) == 3 and fs.maha_cls.tolist() == [0, 1, 2]
    grown = copy.deepcopy(m)
    grown.head = pl.extend_head(grown.head)
    Xb = np.concatenate([Xtr, _blob(protos[3], 100, rng)])
    yb = np.concatenate([ytr, np.full(100, 3, dtype=np.int64)])
    fs.refresh(grown, Xb, yb, Xva)
    assert len(fs.thr) == 4 and fs.maha_cls.tolist() == [0, 1, 2, 3]
