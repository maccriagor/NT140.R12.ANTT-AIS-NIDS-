# scorers.py -- Week 3 step 2: feature-space scorers with per-predicted-class thresholds
import numpy as np, torch
import torch.nn.functional as Fn
from sklearn.cluster import KMeans
import pipeline
import skeleton as sk

@torch.no_grad()
def _feats_logits(model, X, bs=2048):
    model.eval(); F, L = [], []
    for i in range(0, len(X), bs):
        f = model.backbone(sk.to_input(torch.from_numpy(X[i:i+bs])))
        F.append(f); L.append(model.head(f))
    return torch.cat(F).float(), torch.cat(L).float()

class FeatureScorer:
    """score = distance in feature space; HIGHER = MORE UNKNOWN.
    kind='knn'   : k-th nearest training row OF THE PREDICTED CLASS (L2-normalised 256-d features)
    kind='kmeans': nearest k-means centroid of the predicted class (L2-normalised 256-d features)
    kind='maha'  : GLOBAL squared Mahalanobis distance to the nearest class mean (any known class), one shared within-class
                   covariance with shrinkage `shrink`, on the RAW 256-d features, as in diagnostic.py.
                   The predicted class plays no part in the score; at most `bank_cap` train rows per class are used.
    thr_mode='per_class' (default): threshold per predicted class = `coverage` quantile of known-VALIDATION scores;
                   classes with < min_val validation predictions fall back to the pooled threshold.
    thr_mode='pooled': one pooled threshold for every class."""

    def __init__(self, kind="knn", k=5, n_centroids=8, centroid_overrides=None,
                 bank_cap=5000, coverage=0.95, min_val=30, seed=0, thr_mode="per_class", shrink=0.01):
        assert kind in ("knn", "kmeans", "maha")
        assert thr_mode in ("per_class", "pooled")
        self.kind, self.k, self.n_centroids = kind, k, n_centroids
        self.overrides = centroid_overrides or {}      # e.g. {benign_idx: 32}
        self.bank_cap, self.coverage, self.min_val, self.seed = bank_cap, coverage, min_val, seed
        self.thr_mode, self.shrink = thr_mode, shrink
        self.bank, self.thr, self.pooled = {}, None, None
        self.maha_cls = self.mus = self.P = None       # kind='maha' statistics

    def _build_maha(self, model, X_tr, y_tr):
        rng = np.random.default_rng(self.seed)         # same draw order as the knn bank, so a capped memory bank is identical
        keep = []
        for c in np.unique(y_tr):
            idx = np.where(y_tr == c)[0]
            if len(idx) > self.bank_cap:
                idx = idx[rng.choice(len(idx), self.bank_cap, replace=False)]
            keep.append(idx)
        keep = np.concatenate(keep)
        F, _ = _feats_logits(model, X_tr[keep]); F = F.double()
        y = np.asarray(y_tr)[keep]
        cls = np.unique(y)
        mus = torch.stack([F[torch.from_numpy(np.where(y == c)[0])].mean(0) for c in cls])
        d = F - mus[torch.from_numpy(np.searchsorted(cls, y))]
        cov = d.T @ d / len(F)
        cov = cov + self.shrink * torch.trace(cov) / cov.shape[0] * torch.eye(cov.shape[0], dtype=cov.dtype)
        self.bank = {}
        self.maha_cls, self.mus, self.P = cls, mus, torch.linalg.inv(cov)   # shrinkage handles dead/constant ReLU units

    def _score_maha(self, F, bs=8192):
        F = F.double()
        if len(F) == 0:
            return torch.zeros(0, dtype=torch.double)
        out = []
        for i in range(0, len(F), bs):
            Fb, q = F[i:i+bs], None
            for j in range(len(self.maha_cls)):
                d = Fb - self.mus[j]
                qj = ((d @ self.P) * d).sum(1)
                q = qj if q is None else torch.minimum(q, qj)
            out.append(q)
        return torch.cat(out)

    def _build_bank(self, model, X_tr, y_tr):
        if self.kind == "maha":
            return self._build_maha(model, X_tr, y_tr)
        F, _ = _feats_logits(model, X_tr); F = Fn.normalize(F, dim=1)
        rng = np.random.default_rng(self.seed)
        self.bank = {}
        for c in np.unique(y_tr):
            Fc = F[torch.from_numpy(np.where(y_tr == c)[0])]
            if self.kind == "knn":
                if len(Fc) > self.bank_cap:
                    Fc = Fc[torch.from_numpy(rng.choice(len(Fc), self.bank_cap, replace=False))]
                self.bank[int(c)] = Fc
            else:
                n = min(self.overrides.get(int(c), self.n_centroids), len(Fc))
                km = KMeans(n_clusters=n, n_init=3, random_state=self.seed).fit(Fc.numpy())
                self.bank[int(c)] = torch.from_numpy(km.cluster_centers_).float()

    def _score_feats(self, F, pred, bs=2048):
        if self.kind == "maha":
            return self._score_maha(F)
        F = Fn.normalize(F, dim=1); out = torch.full((len(F),), float("inf"))
        for c in np.unique(pred):
            idx = np.where(pred == c)[0]; bank = self.bank.get(int(c))
            if bank is None: continue                 # unfitted class -> inf -> flagged (visible failure)
            for i in range(0, len(idx), bs):
                sel = torch.from_numpy(idx[i:i+bs])
                d = torch.cdist(F[sel], bank)
                out[sel] = (d.topk(min(self.k, d.shape[1]), largest=False).values[:, -1]
                            if self.kind == "knn" else d.min(1).values)
        return out

    def fit(self, model, X_tr, y_tr, X_va):
        """X_tr/y_tr: known TRAIN rows (bank). X_va: known VALIDATION rows (thresholds only)."""
        self._build_bank(model, X_tr, y_tr)
        F, L = _feats_logits(model, X_va); pred = L.argmax(1).numpy()
        s = self._score_feats(F, pred).numpy()
        self.pooled = float(np.quantile(s, self.coverage))
        n_cls = L.shape[1]; self.thr = np.full(n_cls, self.pooled)
        if self.thr_mode == "per_class":
            for c in range(n_cls):
                m = pred == c
                if m.sum() >= self.min_val:
                    self.thr[c] = np.quantile(s[m], self.coverage)
        return self

    def score(self, model, X):
        F, L = _feats_logits(model, X); pred = L.argmax(1).numpy()
        return self._score_feats(F, pred).numpy(), pred

    def refresh(self, model, X_tr, y_tr, X_va):       # call after each accepted update
        return self.fit(model, X_tr, y_tr, X_va)

def make_detect_unknown(scorer):
    """Drop-in for pipeline.detect_unknown(m, x, t, temperature=1.0) -> (conf, pred, is_unknown).
    t and temperature are ignored: thresholds live in the scorer. conf = -score, so a higher
    value still means 'more known', like softmax confidence."""
    def detect_unknown(m, x, t=None, temperature=1.0):
        s, pred = scorer.score(m, np.asarray(x))
        return -s, pred, s > scorer.thr[pred]
    return detect_unknown

class HybridScorer:
    """Flag if softmax confidence is low OR kNN distance (to the predicted class's bank) is high.
    One shared per-component rate `alpha`, bisected on known VALIDATION so the OR rate = target_fu."""

    def __init__(self, target_fu=0.05, k=5, bank_cap=5000, min_val=30, seed=0):
        self.knn = FeatureScorer("knn", k=k, bank_cap=bank_cap, min_val=min_val, seed=seed)
        self.target, self.min_val = target_fu, min_val
        self.alpha = self.t_soft = self.thr = None

    def _thresholds(self, alpha):
        m_all = self.s_val
        pooled = float(np.quantile(m_all, 1 - alpha))
        thr = np.full(self.n_cls, pooled)
        for c in range(self.n_cls):
            m = self.pred_val == c
            if m.sum() >= self.min_val:
                thr[c] = np.quantile(self.s_val[m], 1 - alpha)
        return float(np.quantile(self.c_val, alpha)), thr

    def _flags_val(self, alpha):
        t, thr = self._thresholds(alpha)
        return (self.c_val < t) | (self.s_val > thr[self.pred_val])

    def fit(self, model, X_tr, y_tr, X_va):
        self.knn._build_bank(model, X_tr, y_tr)
        F, L = _feats_logits(model, X_va)
        self.pred_val = L.argmax(1).numpy(); self.n_cls = L.shape[1]
        self.c_val = torch.softmax(L, 1).max(1).values.numpy()
        self.s_val = self.knn._score_feats(F, self.pred_val).numpy()
        lo, hi = 0.0, self.target                      # alpha <= target; OR rate is increasing in alpha
        for _ in range(30):
            a = (lo + hi) / 2
            if self._flags_val(a).mean() > self.target: hi = a
            else: lo = a
        self.alpha = lo
        self.t_soft, self.thr = self._thresholds(lo)
        return self

    def parts(self, model, X):
        F, L = _feats_logits(model, X); pred = L.argmax(1).numpy()
        c = torch.softmax(L, 1).max(1).values.numpy()
        return c, self.knn._score_feats(F, pred).numpy(), pred

    def ratio(self, model, X):
        """Continuous score; > 1.0 exactly when the OR rule flags."""
        c, s, pred = self.parts(model, X)
        r_soft = (1 - c) / max(1 - self.t_soft, 1e-6)
        r_knn = s / np.maximum(self.thr[pred], 1e-4)
        return np.maximum(r_soft, r_knn), r_soft, r_knn

    def score(self, model, X):
        c, s, pred = self.parts(model, X)
        return c, s, pred

    def refresh(self, model, X_tr, y_tr, X_va):
        return self.fit(model, X_tr, y_tr, X_va)

def make_detect_unknown_hybrid(h):
    def detect_unknown(m, x, t=None, temperature=1.0):
        c, s, pred = h.score(m, np.asarray(x))
        return c, pred, (c < h.t_soft) | (s > h.thr[pred])
    return detect_unknown