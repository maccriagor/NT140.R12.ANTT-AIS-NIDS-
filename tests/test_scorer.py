# tests/test_scorers.py
import numpy as np, torch, torch.nn as nn
import scorers
from pipeline import collect_from_flags,window_collection_report

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(1500, 16), nn.ReLU())
        self.head = nn.Linear(16, 3)
    def forward(self, x): return self.head(self.backbone(x))

def _data(n, protos, rng):
    y = rng.integers(0, len(protos), n)
    X = np.clip(protos[y] + rng.normal(0, 8, (n, 1500)), 0, 255).astype(np.uint8)
    return X, y

def _setup(kind, **kw):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    protos = rng.integers(0, 256, (3, 1500)).astype(float)
    m = Tiny()
    Xtr, ytr = _data(3000, protos, rng)
    Xva, _ = _data(3000, protos, rng)
    Xte, yte = _data(3000, protos, rng)

    # brief full-batch training so predicted class == true class
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    xt = torch.from_numpy(Xtr).float() / 255; yt = torch.from_numpy(ytr)
    for _ in range(100):
        opt.zero_grad()
        nn.functional.cross_entropy(m(xt), yt).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        acc = (m(torch.from_numpy(Xte).float() / 255).argmax(1).numpy() == yte).mean()
    assert acc > 0.99, f"toy model failed to train (acc={acc:.3f}); test premise invalid"

    fs = scorers.FeatureScorer(kind, n_centroids=4, min_val=30, **kw).fit(m, Xtr, ytr, Xva)
    return m, fs, Xtr, ytr, Xva, Xte, rng

def test_known_false_unknown_near_target():
    for kind in ("knn", "kmeans"):
        m, fs, _, _, _, Xte, _ = _setup(kind)
        _, _, fl = scorers.make_detect_unknown(fs)(m, Xte, None)
        assert fl.mean() < 0.12          # target is 0.05 (coverage 0.95)

def test_far_rows_flagged_and_shapes():
    m, fs, _, _, _, _, rng = _setup("knn")
    Xu = rng.integers(0, 256, (500, 1500)).astype(np.uint8)
    conf, pred, fl = scorers.make_detect_unknown(fs)(m, Xu, None, temperature=1.0)
    assert conf.shape == pred.shape == fl.shape == (500,)
    assert fl.mean() > 0.5

def test_small_class_uses_pooled_threshold():
    m, _, Xtr, ytr, Xva, _, _ = _setup("knn")
    fs2 = scorers.FeatureScorer("knn", min_val=10**9).fit(m, Xtr, ytr, Xva)
    assert np.allclose(fs2.thr, fs2.pooled)
    
def test_hybrid_known_rate_and_or_rule():
    m, _, Xtr, ytr, Xva, Xte, rng = _setup("knn")
    h = scorers.HybridScorer(target_fu=0.05, min_val=30).fit(m, Xtr, ytr, Xva)
    assert 0 <= h.alpha <= 0.05
    ratio, r_soft, r_knn = h.ratio(m, Xte)
    _, _, fl = scorers.make_detect_unknown_hybrid(h)(m, Xte, None)
    assert fl.mean() < 0.12
    assert ((ratio > 1) == fl).mean() > 0.99          # continuous score agrees with the OR rule
    Xu = rng.integers(0, 256, (500, 1500)).astype(np.uint8)
    assert scorers.make_detect_unknown_hybrid(h)(m, Xu, None)[2].mean() > 0.5

def test_window_needs_full_window():
    flags = [1]*6 + [0]*24
    out, col = collect_from_flags(flags, 30, 6)
    assert out == list(range(6)) and col.windows_triggered == 1

def test_window_below_threshold():
    out, col = collect_from_flags([1]*5 + [0]*100, 30, 6)
    assert out == [] and col.windows_triggered == 0

def test_flagged_only_and_no_duplicates():
    flags = np.zeros(100, bool); flags[[10, 14, 20, 25, 33, 39]] = True   # span = 30, fits one window
    out, col = collect_from_flags(flags, 30, 6)
    assert out == [10, 14, 20, 25, 33, 39]          # flagged only, each index once, stream order
    assert len(out) == len(set(out))

def test_window_boundary_span_31_does_not_trigger():
    flags = np.zeros(100, bool); flags[[10, 14, 20, 25, 33, 40]] = True   # span = 31, no window holds all six
    out, col = collect_from_flags(flags, 30, 6)
    assert out == [] and col.windows_triggered == 0

def test_scattered_flags_that_run4_would_miss():
    flags = np.zeros(60, bool); flags[::5] = True    # 6 flags in every 30, never 2 in a row
    out, _ = collect_from_flags(flags, 30, 6)
    assert len(out) > 0

def test_stream_order_and_cap():
    flags = np.ones(1000, bool)
    out, col = collect_from_flags(flags, 30, 6)
    assert out == sorted(out) and len(out) == 1000   # raw count is uncapped
    rep = window_collection_report(out, col, np.ones(1000, bool), cap=320)
    assert rep.buffer_size == 320 and rep.raw_eligible == 1000 and rep.buffer_purity == 1.0

def test_spurious_window_counted():
    flags = np.zeros(100, bool); flags[40:46] = True
    out, col = collect_from_flags(flags, 30, 6)
    rep = window_collection_report(out, col, np.zeros(100, bool))   # no true attack anywhere
    assert rep.spurious_windows == col.windows_triggered > 0 and rep.buffer_purity == 0.0