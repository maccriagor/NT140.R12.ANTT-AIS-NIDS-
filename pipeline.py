"""
AIS-NIDS weeks 3-6: unknown detector, temperature scaling, stream rule, memory module,
incremental update (paper 4-step + KD/L2/WA extensions), validation gate, and structured experiment dumps.

Run (from the repo root, after skeleton.py has produced weights or let this script train them):
      python pipeline.py --smoke                    # tiny data, writes only to ./smoke_out
      python pipeline.py --model mlp                # loads weights/mlp_seed42.pt, trains it if missing
      python pipeline.py --model mlp --dedup --coverage 0.95 --gate-min-support 30 --who Khiem
      python pipeline.py --model mlp --dedup --sweep 0.80,0.90,0.95,0.99 --temp-scale
      python pipeline.py --model mlp --dedup --dump results/run_dedup_seed42.json --who Khiem

Episode per unknown class (order Hulk -> Bot -> slowloris, plan section 8):
    stream = BENIGN block + first 60% of the unknown class + BENIGN block
    detect_unknown -> StreamCollector (runs < 4 dropped) -> incremental_update -> gate -> commit / discard
    the last 40% of the unknown class is held out for the before/after check.
Then the benign negative test (paper Table 5): BENIGN rows posing as a new attack; the gate should reject.

Decisions taken here (also documented in results.md):
  - t is calibrated on known-class VALIDATION rows only (coverage 0.95 -> 95% of known val rows pass).
  - Optional temperature scaling (--temp-scale) fits T on known-class validation logits via NLL before calibrating t.
  - VD1 is drawn from the validation split (not the test split as in the paper), so test stays clean.
  - All runs >= min_run that come out of one episode are merged into one candidate class. Benign runs that
    were falsely flagged can therefore contaminate it; the purity number in the log measures that.
  - Gate: ACCEPT iff max per-class forgetting < 10 points AND average-accuracy drop <= 5 points
    (Algorithm 1 line 22 read as "drop of at most 5 points"). Both total drop (including the new class)
    and old-class-only drop are reported (--drop-mode chooses which one enforces the gate).
"""
import argparse
import copy
import json
import hashlib
import os
from dataclasses import asdict, dataclass, field,is_dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from preprocess import print_dedup_stats, resolve_payload_conflicts, resolve_payload_conflicts_known_only, _canonical_payload_key
import skeleton as sk

Split = Tuple[np.ndarray, np.ndarray]           # (X uint8 (n,1500), y int64 (n,))

UNKNOWN_ORDER = list(sk.UNKNOWN_KEYS)    # episode order from plan section 8
BENIGN_NAME = "BENIGN"
_SCORER_TYPES = ("softmax", "knn", "kmeans", "hybrid")
_ACTIVE_SCORER_TYPE = "softmax"
_FITTED_SCORERS: Dict[str, object] = {}

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def n_outputs(model: nn.Module) -> int:
    return model.head.out_features

def canon_keys(X):
    X = np.ascontiguousarray(X[:, :sk.N_BYTES])          # payload only, even with --extra-feats
    return [_canonical_payload_key(r.tobytes()) for r in X]

def row_hashes(X):
    X = np.ascontiguousarray(X[:, :sk.N_BYTES])          # payload only, even with --extra-feats
    return np.array([hashlib.md5(r.tobytes()).hexdigest() for r in X])

def _as_uint8_batch(x) -> torch.Tensor:
    """Accept one packet (1500,) or a batch (n,1500), numpy or torch, always uint8 0..255.
    Floats are refused on purpose: sk.to_input divides by 255, so pre-scaled input would be scaled twice."""
    t = torch.as_tensor(x)
    if t.dtype != torch.uint8:
        raise TypeError(f"expected uint8 payload bytes, got {t.dtype}")
    return t.unsqueeze(0) if t.dim() == 1 else t


def fit_temperature(model: nn.Module, X_val: np.ndarray, y_val: np.ndarray, batch_size: int = 2048) -> float:
    """Fit temperature scalar T > 0 on known validation logits by minimizing cross-entropy (NLL)."""
    model.eval()
    X_t = _as_uint8_batch(X_val)
    with torch.no_grad():
        logits_list = [model(sk.to_input(X_t[i:i + batch_size])) for i in range(0, len(X_t), batch_size)]
        logits = torch.cat(logits_list, dim=0)
    targets = torch.as_tensor(y_val, dtype=torch.long)
    T = nn.Parameter(torch.ones(1) * 1.5)
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T.clamp_min(0.05), targets)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.detach().clamp_min(0.05).item())


@torch.no_grad()
def predict_conf(model: nn.Module, X, batch_size: int = 2048, temperature: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Max softmax probability (optionally temperature-scaled) and argmax class for every row."""
    model.eval()
    X = _as_uint8_batch(X)
    if len(X) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    confs, preds = [], []
    inv_t = 1.0 / max(float(temperature), 1e-6)
    for i in range(0, len(X), batch_size):
        logits = model(sk.to_input(X[i:i + batch_size])) * inv_t
        p = torch.softmax(logits, dim=1)
        c, k = p.max(dim=1)
        confs.append(c.numpy())
        preds.append(k.numpy())
    return np.concatenate(confs), np.concatenate(preds)


def train_epochs(model: nn.Module, X: np.ndarray, y: np.ndarray, epochs: int, lr: float) -> List[float]:
    """Plain supervised training reusing skeleton's loader and epoch loop."""
    loader = sk.make_loader(X, y, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    return [sk.train_one_epoch(model, loader, opt, loss_fn) for _ in range(epochs)]


def set_active_scorer(scorer_type: str = "softmax", scorer=None) -> None:
    """Choose the detector used by detect_unknown when scorer_type is not passed explicitly.
    "softmax" needs no object; "knn"/"kmeans" need a fitted scorers.FeatureScorer, "hybrid" a fitted scorers.HybridScorer."""
    global _ACTIVE_SCORER_TYPE
    if scorer_type not in _SCORER_TYPES:
        raise ValueError(f"scorer_type must be one of {_SCORER_TYPES}, got '{scorer_type}'")
    if scorer_type != "softmax":
        if scorer is None:
            raise ValueError(f"scorer_type '{scorer_type}' needs a fitted scorer object")
        _FITTED_SCORERS[scorer_type] = scorer
    _ACTIVE_SCORER_TYPE = scorer_type


def detect_unknown(model: nn.Module, x, t: float, temperature: float = 1.0, scorer_type: Optional[str] = None):
    """Flag packets that look unknown. Returns (conf, pred, is_unknown) as numpy arrays; `pred` is still the closest known class.
    scorer_type None -> the active scorer (default "softmax": flag when max softmax confidence < t, the original behaviour).
    knn / kmeans / hybrid ignore t and temperature: their thresholds live inside the fitted scorer."""
    st = _ACTIVE_SCORER_TYPE if scorer_type is None else scorer_type
    if st == "softmax":
        conf, pred = predict_conf(model, x, temperature=temperature)
        return conf, pred, conf < t
    sc = _FITTED_SCORERS.get(st)
    if sc is None:
        raise RuntimeError(f"scorer_type '{st}' requested but no fitted scorer is registered; call set_active_scorer first")
    if len(sc.thr) != n_outputs(model):
        raise RuntimeError(f"'{st}' scorer was fitted for {len(sc.thr)} classes but the model has {n_outputs(model)} outputs: "
                           "its statistics must be refreshed after an accepted update (Week 6 step 2)")
    import scorers                                   # lazy: scorers imports this module
    if st == "hybrid":
        return scorers.make_detect_unknown_hybrid(sc)(model, x, t, temperature)
    return scorers.make_detect_unknown(sc)(model, x, t, temperature)

# ----------------------------------------------------------------------------
# 2. Week 3: unknown detector (softmax threshold)
# ----------------------------------------------------------------------------


def calibrate_threshold(model: nn.Module, X_val_known: np.ndarray, coverage: float = 0.95,
                        temperature: float = 1.0) -> float:
    """t such that `coverage` of known validation packets have confidence >= t.
    Never tune t on unknown classes."""
    conf, _ = predict_conf(model, X_val_known, temperature=temperature)
    return float(np.quantile(conf, 1.0 - coverage))


def unknown_detection_report(model, t, X_known_test, y_known_test, unknown_sets: Dict[str, np.ndarray],
                             class_names: List[str], temperature: float = 1.0) -> Dict[str, float]:
    """Week 3 table: per-unknown-class flag rate, false-unknown rate (overall and BENIGN), confidence gap."""
    conf_k, _, flag_k = detect_unknown(model, X_known_test, t, temperature=temperature)
    rep = {
        "temperature": float(temperature),
        "t": float(t),
        "false_unknown_all": float(flag_k.mean()),
        "mean_conf_known": float(conf_k.mean()),
    }
    if BENIGN_NAME in class_names:
        b = y_known_test == class_names.index(BENIGN_NAME)
        rep["false_unknown_benign"] = float(flag_k[b].mean()) if b.any() else float("nan")
    unk_confs = []
    for name, Xu in unknown_sets.items():
        conf_u, _, flag_u = detect_unknown(model, Xu, t, temperature=temperature)
        rep[f"flag_rate[{name}]"] = float(flag_u.mean())
        rep[f"mean_conf[{name}]"] = float(conf_u.mean())
        unk_confs.append(conf_u)
    if unk_confs:
        all_u = np.concatenate(unk_confs)
        rep["mean_conf_unknown"] = float(all_u.mean())
        rep["conf_gap"] = float(conf_k.mean() - all_u.mean())
    return rep

# ----------------------------------------------------------------------------
# Testing function
# ----------------------------------------------------------------------------




# ----------------------------------------------------------------------------
# 3a. Week 4: continuous stream rule
# ----------------------------------------------------------------------------

from collections import deque
from dataclasses import dataclass, field


class WindowCollector:
    """k-of-W density rule. Whenever the last `window` packets contain >= `min_flags` flagged packets,
    every flagged packet in that window that has not been collected yet is emitted (flagged only,
    never the unflagged ones in between). Items are stream indices.

    Windows start only once full (start_full=True), so the first window ends at index window-1.
    Emission order is stream order: a new window can only add indices after the previous trigger."""

    def __init__(self, window: int = 30, min_flags: int = 6, start_full: bool = True):
        assert 1 <= min_flags <= window
        self.window, self.min_flags, self.start_full = window, min_flags, start_full
        self._win: deque = deque(maxlen=window)      # (index, is_flagged)
        self._collected: set = set()
        self.trigger_ends: list = []                 # stream index at which each triggered window ends
        self.trigger_episodes: int = 0               # maximal runs of consecutive triggered windows
        self._prev_triggered = False

    @property
    def windows_triggered(self) -> int:
        return len(self.trigger_ends)

    def push(self, idx: int, is_flagged: bool) -> list:
        """Feed one packet. Returns the newly collected indices (possibly empty)."""
        self._win.append((idx, bool(is_flagged)))
        if self.start_full and len(self._win) < self.window:
            return []
        if sum(f for _, f in self._win) < self.min_flags:
            self._prev_triggered = False
            return []
        self.trigger_ends.append(idx)
        if not self._prev_triggered:
            self.trigger_episodes += 1
        self._prev_triggered = True
        new = [i for i, f in self._win if f and i not in self._collected]
        self._collected.update(new)
        return new


def collect_from_flags(flags, window: int = 30, min_flags: int = 6):
    """Pure function of a boolean flag vector. Returns (collected indices in stream order, collector)."""
    col = WindowCollector(window, min_flags)
    out: list = []
    for i, f in enumerate(flags):
        out.extend(col.push(i, bool(f)))
    return out, col


def collect_unknown_window(model, X_stream, t, window=30, min_flags=6, temperature=1.0):
    """Counterpart of collect_unknown_runs: detect, then apply the window rule."""
    _, _, flags = detect_unknown(model, X_stream, t, temperature=temperature)
    collected, col = collect_from_flags(flags, window, min_flags)
    return collected, flags, col


@dataclass
class CollectionReport:
    rule: str
    windows_triggered: int
    trigger_episodes: int
    spurious_windows: int          # triggered windows containing no true unknown packet
    raw_eligible: int              # flagged packets collected, before the cap
    buffer_size: int               # after the cap
    buffer_purity: float           # fraction of buffer with the target unknown label
    attack_share_raw: float        # true unknown packets in raw_eligible / all true unknown packets
    attack_share_buffer: float
    extra: dict = field(default_factory=dict)


def window_collection_report(collected, col, is_att, cap=320, rule=None) -> CollectionReport:
    is_att = np.asarray(is_att, bool)
    buf = list(collected)[:cap] 
    trig = getattr(col, "trigger_ends", [])                      # stream order, same as StreamCollector today
    n_att = max(int(is_att.sum()), 1)
    spurious = sum(1 for e in trig if not is_att[max(0, e - col.window + 1): e + 1].any())
    return CollectionReport(
        rule=rule or f"window{col.min_flags}of{col.window}",
        windows_triggered=len(trig),
        trigger_episodes=getattr(col, "trigger_episodes", 0),
        spurious_windows=spurious,
        raw_eligible=len(collected),
        buffer_size=len(buf),
        buffer_purity=float(is_att[buf].mean()) if buf else 0.0,
        attack_share_raw=float(is_att[list(collected)].sum()) / n_att if len(collected) else 0.0,
        attack_share_buffer=float(is_att[buf].sum()) / n_att if buf else 0.0,
    )

class StreamCollector:
    """Buffers consecutive unknown packets. The counter resets whenever a packet is NOT unknown:
    a run shorter than `min_len` is discarded as bad data, a run of >= `min_len` is emitted whole.

    `item` can be the packet itself or its index in the stream (the pipeline uses indices so it can
    measure purity afterwards)."""

    def __init__(self, min_len: int = 4):
        self.min_len = min_len
        self._buf: list = []
        self.kept_runs: int = 0
        self.discarded_runs: int = 0
        self.discarded_packets: int = 0

    @property
    def current_len(self) -> int:
        return len(self._buf)

    def push(self, item, is_unknown: bool) -> Optional[list]:
        """Feed one packet. Returns a completed run (list of items) when a valid run just ended."""
        if is_unknown:
            self._buf.append(item)
            return None
        return self._close()

    def flush(self) -> Optional[list]:
        """End of stream: close whatever run is open."""
        return self._close()

    def _close(self) -> Optional[list]:
        if not self._buf:
            return None
        run, self._buf = self._buf, []
        if len(run) >= self.min_len:
            self.kept_runs += 1
            return run
        self.discarded_runs += 1
        self.discarded_packets += len(run)
        return None


def collect_unknown_runs(model, X_stream: np.ndarray, t: float, min_len: int = 4, temperature: float = 1.0):
    """Detect over an ordered stream and apply the stream rule. Returns (runs as index lists, flags, collector)."""
    _, _, flags = detect_unknown(model, X_stream, t, temperature=temperature)
    col = StreamCollector(min_len)
    runs = []
    for i, f in enumerate(flags):
        r = col.push(i, bool(f))
        if r is not None:
            runs.append(r)
    r = col.flush()
    if r is not None:
        runs.append(r)
    return runs, flags, col


# ----------------------------------------------------------------------------
# 3b. Week 4: memory module (ILD1 exemplars + VD1 validation set)
# ----------------------------------------------------------------------------
def per_class_sample(y: np.ndarray, frac: float, rng: np.random.Generator, min_per_class: int = 1) -> np.ndarray:
    """Indices of a random `frac` of every class (at least `min_per_class`, so rare classes are not lost)."""
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        k = min(len(idx), max(min_per_class, int(round(frac * len(idx)))))
        keep.append(rng.choice(idx, size=k, replace=False))
    return np.sort(np.concatenate(keep))

def capped_bank_index(y: np.ndarray, cap: int, seed: int = 0) -> np.ndarray:
    """Row indices of at most `cap` rows per class. Drawn exactly as scorers.FeatureScorer._build_bank does
    (one rng, classes in np.unique order, a draw only for classes above the cap), so the bank equals Week 3's."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) > cap:
            idx = idx[rng.choice(len(idx), cap, replace=False)]
        keep.append(idx)
    return np.concatenate(keep)

@dataclass
class MemoryModule:
    ild1_X: np.ndarray
    ild1_y: np.ndarray
    vd1_X: np.ndarray
    vd1_y: np.ndarray
    ild_frac: float = 0.05
    vd_frac: float = 0.10
    ild_min_per_class: int = 30
    vd_min_per_class: int = 30
    seed: int = sk.SEED
    vd_new_frac: float = 0.20               # holdout for a NEW class (the old-class VD1 keeps vd_frac / vd_min_per_class)
    vd_new_min: int = 50
    # Week 6: data for the feature-space scorers. Raw uint8 rows are stored, never features, because the backbone is
    # fine-tuned by every accepted update and the features must then be recomputed.
    bank_X: Optional[np.ndarray] = None     # at most bank_cap train rows per class
    bank_y: Optional[np.ndarray] = None
    cal_X: Optional[np.ndarray] = None      # known VALIDATION rows (full split), used only to calibrate scorer thresholds
    cal_y: Optional[np.ndarray] = None
    bank_cap: int = 5000
    bank_seed: int = 0                      # same default as scorers.FeatureScorer(seed=0)

    @classmethod
    def build(cls, train: Split, vd_source: Split, ild_frac: float = 0.05, vd_frac: float = 0.10,
              ild_min_per_class: int = 30, vd_min_per_class: int = 30, seed: int = sk.SEED,
              bank_cap: int = 5000, bank_seed: int = 0,
              vd_new_frac: float = 0.20, vd_new_min: int = 50) -> "MemoryModule":
        """ILD1 = max(ild_frac, ild_min_per_class) of every known class from the training split.
        VD1  = max(vd_frac, vd_min_per_class) of every known class from `vd_source` (validation split).
        Scorer bank = up to bank_cap training rows per class; scorer calibration set = the whole `vd_source`."""
        rng = np.random.default_rng(seed)
        ti = per_class_sample(train[1], ild_frac, rng, min_per_class=ild_min_per_class)
        vi = per_class_sample(vd_source[1], vd_frac, rng, min_per_class=vd_min_per_class)
        bi = capped_bank_index(train[1], bank_cap, bank_seed)
        return cls(train[0][ti].copy(), train[1][ti].copy(), vd_source[0][vi].copy(), vd_source[1][vi].copy(),
                   ild_frac, vd_frac, ild_min_per_class, vd_min_per_class, seed,
                   vd_new_frac=vd_new_frac, vd_new_min=vd_new_min,
                   bank_X=train[0][bi].copy(), bank_y=train[1][bi].copy(),
                   cal_X=vd_source[0].copy(), cal_y=vd_source[1].copy(),
                   bank_cap=bank_cap, bank_seed=bank_seed)

    @property
    def ild1(self) -> Split:
        return self.ild1_X, self.ild1_y

    @property
    def vd1(self) -> Split:
        return self.vd1_X, self.vd1_y

    def split_new_class(self, X_new: np.ndarray, new_label: int,
                        vd_frac: Optional[float] = None, vd_min: Optional[int] = None) -> Tuple[np.ndarray, Split]:
        """Hold out max(vd_new_frac, vd_new_min) of a collected stream (capped at half the stream) as VD1 rows."""
        eff_frac = self.vd_new_frac if vd_frac is None else vd_frac
        eff_min = self.vd_new_min if vd_min is None else vd_min
        rng = np.random.default_rng(self.seed + new_label)
        perm = rng.permutation(len(X_new))
        if len(X_new) >= 2:
            target = max(eff_min, int(round(eff_frac * len(X_new))))
            n_vd = max(1, min(len(X_new) // 2, target))
        else:
            n_vd = 0
        vd_idx, tr_idx = perm[:n_vd], perm[n_vd:]
        vd_new = (X_new[vd_idx], np.full(len(vd_idx), new_label, dtype=np.int64))
        return X_new[tr_idx], vd_new

    def commit_new_class(self, X_train_new: np.ndarray, vd_new: Split, new_label: int) -> None:
        """After ACCEPT: store max(ild_frac, ild_min_per_class) of the new class as exemplars and its held-out rows in VD1.
        Also adds the new class to the scorer bank (all its training rows, up to bank_cap) and its held-out rows to the
        scorer calibration set."""
        rng = np.random.default_rng(self.seed + 1000 + new_label)
        k = min(len(X_train_new), max(self.ild_min_per_class, int(round(self.ild_frac * len(X_train_new)))))
        pick = rng.choice(len(X_train_new), size=k, replace=False)
        self.ild1_X = np.concatenate([self.ild1_X, X_train_new[pick]])
        self.ild1_y = np.concatenate([self.ild1_y, np.full(k, new_label, dtype=np.int64)])
        self.vd1_X = np.concatenate([self.vd1_X, vd_new[0]])
        self.vd1_y = np.concatenate([self.vd1_y, vd_new[1]])
        if self.bank_X is not None:
            Xb = X_train_new
            if len(Xb) > self.bank_cap:
                Xb = Xb[np.random.default_rng(self.bank_seed + new_label).choice(len(Xb), self.bank_cap, replace=False)]
            self.bank_X = np.concatenate([self.bank_X, Xb])
            self.bank_y = np.concatenate([self.bank_y, np.full(len(Xb), new_label, dtype=np.int64)])
            self.cal_X = np.concatenate([self.cal_X, vd_new[0]])
            self.cal_y = np.concatenate([self.cal_y, vd_new[1]])

    def summary(self) -> str:
        s = (f"ILD1 {len(self.ild1_y)} rows / {len(np.unique(self.ild1_y))} classes, "
             f"VD1 {len(self.vd1_y)} rows / {len(np.unique(self.vd1_y))} classes")
        if self.bank_X is not None:
            mb = (self.bank_X.nbytes + self.cal_X.nbytes) / 1e6
            s += f", scorer bank {len(self.bank_y)} rows (cap {self.bank_cap}/class) + calibration {len(self.cal_y)} rows (~{mb:.0f} MB)"
        return s




# ----------------------------------------------------------------------------
# 4. Week 4: incremental update (paper 3.2.4 + regularization extensions)
# ----------------------------------------------------------------------------
def extend_head(old_head: nn.Linear) -> nn.Linear:
    """Same layer with one extra output node. Old rows are copied; the new row keeps PyTorch's default init."""
    new = nn.Linear(old_head.in_features, old_head.out_features + 1, bias=old_head.bias is not None)
    new = new.to(device=old_head.weight.device, dtype=old_head.weight.dtype)
    with torch.no_grad():
        new.weight[:-1].copy_(old_head.weight)
        if old_head.bias is not None:
            new.bias[:-1].copy_(old_head.bias)
    return new


def restore_backbone(model_u: nn.Module, model_b: nn.Module) -> None:
    """Step 3: put every parameter/buffer back to model_b's value except those of `head`."""
    sd_b = model_b.state_dict()
    sd_u = model_u.state_dict()
    for k in sd_u:
        if not k.startswith("head."):
            sd_u[k] = sd_b[k].clone()
    model_u.load_state_dict(sd_u)


@dataclass
class UpdateConfig:
    perturb_epochs: int = 1          # step 2: new class only
    perturb_lr: float = 1e-3
    refine_epochs: int = 10          # step 4: new class + ILD1
    refine_lr: float = 5e-4          # joint refinement learning rate
    lambda_kd: float = 2.0           # old-logit MSE distillation weight (L_KD); 0.0 disables KD
    lambda_l2: float = 1e-3          # parameter L2 anchoring weight (L_L2); 0.0 disables L2
    wa_gamma: float = 0.83           # post-refinement Weight Aligning factor; None/0 disables WA
    new_class_cap: Optional[int] = 320   # step 4 under-sampling; None -> size of the largest ILD1 class
    balance_ild: bool = True         # oversample smaller ILD1 classes to match max_old
    use_pseudo_labels: bool = True   # use model_b argmax on ILD1 rows during refinement


def incremental_update(model_b: nn.Module, X_new: np.ndarray, ild1: Split, new_label: int,
                       cfg: UpdateConfig = UpdateConfig(), seed: int = sk.SEED) -> nn.Module:
    """theta_b -> theta_u in four steps (Algorithm 1, lines 13-17). model_b is never modified."""
    C = n_outputs(model_b)
    if new_label != C:
        raise ValueError(f"new_label must be the next free index {C}, got {new_label}")
    rng = np.random.default_rng(seed + new_label)

    # (1) Initialize: copy of theta_b with one extra output node.
    model_u = copy.deepcopy(model_b)
    model_u.head = extend_head(model_u.head)

    # (2) Learn the new class on its own samples only (this disturbs the backbone heavily).
    y_new = np.full(len(X_new), new_label, dtype=np.int64)
    train_epochs(model_u, X_new, y_new, cfg.perturb_epochs, cfg.perturb_lr)

    # (3) Restore all weights to theta_b except the new class output row, and align new-row norm (WA).
    restore_backbone(model_u, model_b)
    if cfg.wa_gamma is not None and cfg.wa_gamma > 0:
        with torch.no_grad():
            model_u.head.weight[:C].copy_(model_b.head.weight)
            if model_u.head.bias is not None and model_b.head.bias is not None:
                model_u.head.bias[:C].copy_(model_b.head.bias)
            old_norm = model_b.head.weight.norm(dim=1).mean()
            new_norm = model_u.head.weight[C].norm().clamp_min(1e-6)
            model_u.head.weight[C].mul_(old_norm / new_norm)
            if model_u.head.bias is not None and model_b.head.bias is not None:
                model_u.head.bias[C].copy_(model_b.head.bias.mean())

    # (4) Iterative refinement on (under-sampled) new class + ILD1 exemplars
    #     with L_total = L_CE + lambda_kd * L_KD + lambda_l2 * L_L2.
    max_old = int(np.bincount(ild1[1]).max())
    if cfg.balance_ild:
        X_old_bal, y_old_bal = [], []
        for c in np.unique(ild1[1]):
            idx_c = np.flatnonzero(ild1[1] == c)
            if len(idx_c) < max_old:
                pick_c = np.concatenate([idx_c, rng.choice(idx_c, size=max_old - len(idx_c), replace=True)])
            else:
                pick_c = idx_c
            X_old_bal.append(ild1[0][pick_c])
            y_old_bal.append(ild1[1][pick_c])
        X_old_bal = np.concatenate(X_old_bal)
        y_old_bal = np.concatenate(y_old_bal)
    else:
        X_old_bal, y_old_bal = ild1[0], ild1[1]

    cap = cfg.new_class_cap if cfg.new_class_cap is not None else len(X_new)
    sel = rng.choice(len(X_new), size=min(cap, len(X_new)), replace=False)
    X_ref = np.concatenate([X_new[sel], X_old_bal])
    y_ref = np.concatenate([y_new[sel], y_old_bal])

    loader = sk.make_loader(X_ref, y_ref, shuffle=True)
    opt = torch.optim.Adam(model_u.parameters(), lr=cfg.refine_lr)

    model_b.eval()
    model_u.train()
    for _ in range(cfg.refine_epochs):
        for xb, yb in loader:
            inp = sk.to_input(xb)
            logits_u = model_u(inp)
            with torch.no_grad():
                logits_b = model_b(inp)
                yb_eff = yb.clone()
                old_mask = yb < C
                if cfg.use_pseudo_labels:
                    yb_eff[old_mask] = logits_b[old_mask].argmax(dim=1)

            loss_ce = F.cross_entropy(logits_u, yb_eff)
            if cfg.lambda_kd > 0 and old_mask.any():
                loss_kd = F.mse_loss(logits_u[old_mask, :C], logits_b[old_mask])
            else:
                loss_kd = torch.tensor(0.0, device=logits_u.device)

            if cfg.lambda_l2 > 0:
                loss_l2_bb = sum(
                    (pu - pb.detach()).pow(2).sum()
                    for pu, pb in zip(model_u.backbone.parameters(), model_b.backbone.parameters())
                )
                loss_l2_head = (model_u.head.weight[:C] - model_b.head.weight.detach()).pow(2).sum()
                if model_u.head.bias is not None and model_b.head.bias is not None:
                    loss_l2_head = loss_l2_head + (model_u.head.bias[:C] - model_b.head.bias.detach()).pow(2).sum()
                loss_l2 = loss_l2_bb + loss_l2_head
            else:
                loss_l2 = torch.tensor(0.0, device=logits_u.device)

            loss = loss_ce + cfg.lambda_kd * loss_kd + cfg.lambda_l2 * loss_l2
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Post-refinement Weight Aligning (Zhao et al., CVPR 2020)
    if cfg.wa_gamma is not None and cfg.wa_gamma > 0:
        with torch.no_grad():
            old_norm = model_u.head.weight[:C].norm(dim=1).mean()
            new_norm = model_u.head.weight[C].norm().clamp_min(1e-6)
            model_u.head.weight[C].mul_(cfg.wa_gamma * (old_norm / new_norm))

    return model_u


# ----------------------------------------------------------------------------
# 5. Week 5: validation gate (paper 3.2.5)
# ----------------------------------------------------------------------------
def per_class_accuracy(model: nn.Module, vd: Split) -> Dict[int, float]:
    """Recall per class, for classes present in vd that the model can output."""
    X, y = vd
    _, pred = predict_conf(model, X)
    return {int(c): float((pred[y == c] == c).mean()) for c in np.unique(y) if c < n_outputs(model)}


def evaluate_forgetting(model_old: nn.Module, model_new: nn.Module, vd1: Split) -> Dict[int, float]:
    """Forgetting rate per OLD class = acc(current model) - acc(updated model), measured on VD1."""
    acc_old = per_class_accuracy(model_old, vd1)
    acc_new = per_class_accuracy(model_new, vd1)
    return {c: acc_old[c] - acc_new[c] for c in acc_old}


def evaluate_avg_accuracy(model: nn.Module, vd1: Split) -> float:
    """Average incremental accuracy: mean per-class accuracy over all classes the model has learned."""
    acc = per_class_accuracy(model, vd1)
    return float(np.mean(list(acc.values())))


@dataclass
class GateResult:
    accept: bool
    forgetting: Dict[int, float]
    max_forgetting: float
    worst_class: Optional[int]
    avg_old: float
    avg_new: float
    avg_drop: float
    old_only_drop: float = 0.0
    new_class_acc: Optional[float] = None
    acc_old_per_class: Dict[int, float] = field(default_factory=dict)
    acc_new_per_class: Dict[int, float] = field(default_factory=dict)
    support: Dict[int, int] = field(default_factory=dict)
    ignored: List[int] = field(default_factory=list)
    reason: str = ""
    gate_mode: str = "strict"
    min_new_acc: float = 0.50


def gate(model_old: nn.Module, model_new: nn.Module, vd1: Split, vd_new: Optional[Split] = None,
         max_forgetting: float = 0.10, max_avg_drop: float = 0.05, min_support: int = 20,
         drop_mode: str = "all", gate_mode: str = "strict", min_new_acc: float = 0.50) -> GateResult:
    """ACCEPT iff max per-class forgetting (over classes with >= min_support VD1 rows) < max_forgetting
    AND avg-accuracy drop <= max_avg_drop.
    `gate_mode`: 'strict' evaluates old classes independently (old_only_drop <= max_avg_drop) and requires
    new_class_acc >= min_new_acc (default 0.50); 'standard' (or 'legacy') checks combined drop only.
    `drop_mode`: used in 'standard' mode ('all' includes the new class in avg_new; 'old' uses old classes only)."""
    if gate_mode not in ("strict", "standard", "legacy"):
        raise ValueError(f"unsupported gate_mode '{gate_mode}'; expected 'strict' or 'standard'")

    old_outputs = n_outputs(model_old)
    if vd_new is None and len(vd1[1]) and np.any(vd1[1] >= old_outputs):
        old_mask = vd1[1] < old_outputs
        new_mask = ~old_mask
        vd_old = (vd1[0][old_mask], vd1[1][old_mask])
        vd_new = (vd1[0][new_mask], vd1[1][new_mask])
    else:
        vd_old = vd1

    fr = evaluate_forgetting(model_old, model_new, vd_old)
    support = {int(c): int((vd_old[1] == c).sum()) for c in np.unique(vd_old[1])}
    eligible = {c: f for c, f in fr.items() if support.get(c, 0) >= min_support}
    ignored = sorted(set(fr) - set(eligible))

    acc_old_map = per_class_accuracy(model_old, vd_old)
    acc_new_old_map = per_class_accuracy(model_new, vd_old)
    if eligible:
        avg_old = float(np.mean([acc_old_map[c] for c in eligible]))
        old_only_new = float(np.mean([acc_new_old_map[c] for c in eligible]))
        elig_new_vals = [acc_new_old_map[c] for c in eligible]
    else:
        vd_all = vd_old if vd_new is None else (np.concatenate([vd_old[0], vd_new[0]]), np.concatenate([vd_old[1], vd_new[1]]))
        avg_old = evaluate_avg_accuracy(model_old, vd_old) if len(vd_old[1]) else 0.0
        old_only_new = evaluate_avg_accuracy(model_new, vd_old) if len(vd_old[1]) else 0.0
        elig_new_vals = [evaluate_avg_accuracy(model_new, vd_all)] if len(vd_all[1]) else []

    new_acc = None
    acc_new_full = dict(acc_new_old_map)
    if vd_new is not None and len(vd_new[1]):
        new_c = int(vd_new[1][0])
        support[new_c] = int((vd_new[1] == new_c).sum())
        new_acc = per_class_accuracy(model_new, vd_new).get(new_c)
        if new_acc is not None:
            acc_new_full[new_c] = new_acc
            if eligible and (gate_mode == "strict" or len(vd_new[1]) >= min_support):
                elig_new_vals.append(new_acc)
    avg_new = float(np.mean(elig_new_vals)) if elig_new_vals else 0.0

    if not eligible:
        worst, max_fr = None, float("inf")
    else:
        worst = max(eligible, key=eligible.get)
        max_fr = eligible[worst]
    drop = avg_old - avg_new
    old_only_drop = avg_old - old_only_new

    ok_fr = max_fr < max_forgetting
    if gate_mode == "strict":
        ok_drop = old_only_drop <= max_avg_drop
        expect_new = (vd_new is not None) or (n_outputs(model_new) > old_outputs)
        ok_new = True if not expect_new else (new_acc is not None and new_acc >= min_new_acc)
        accept = bool(ok_fr and ok_drop and ok_new)
        reasons = []
        if not ok_fr:
            reasons.append(f"maxFR {max_fr:.3f} >= {max_forgetting:.2f}")
        if not ok_drop:
            reasons.append(f"drop(old) {old_only_drop:.3f} > {max_avg_drop:.2f}")
        if not ok_new:
            if new_acc is None:
                reasons.append(f"new_class_acc missing (< {min_new_acc:.2f})")
            else:
                reasons.append(f"new_class_acc {new_acc:.3f} < {min_new_acc:.2f}")
        reason = ("pass (strict: maxFR, old-drop, and new_class_acc within thresholds)"
                  if accept else "reject: " + ", ".join(reasons))
    else:
        eff_drop = old_only_drop if drop_mode == "old" else drop
        ok_drop = eff_drop <= max_avg_drop
        accept = bool(ok_fr and ok_drop)
        reasons = []
        if not ok_fr:
            reasons.append(f"maxFR {max_fr:.3f} >= {max_forgetting:.2f}")
        if not ok_drop:
            reasons.append(f"drop({drop_mode}) {eff_drop:.3f} > {max_avg_drop:.2f}")
        reason = "pass (both maxFR and drop within thresholds)" if accept else "reject: " + ", ".join(reasons)

    return GateResult(
        accept=accept, forgetting=fr, max_forgetting=max_fr, worst_class=worst,
        avg_old=avg_old, avg_new=avg_new, avg_drop=drop, old_only_drop=old_only_drop,
        new_class_acc=new_acc, acc_old_per_class=acc_old_map, acc_new_per_class=acc_new_full,
        support=support, ignored=ignored, reason=reason,
        gate_mode=gate_mode, min_new_acc=min_new_acc,
    )


def print_gate(res: GateResult, class_names: List[str]) -> None:
    worst_name = class_names[res.worst_class] if res.worst_class is not None else "none"
    new_cs = [c for c in res.acc_new_per_class if c not in res.forgetting]
    n_new = res.support.get(new_cs[0]) if new_cs else None
    new_info = ""
    if res.new_class_acc is not None:
        new_info = f" | new class acc {res.new_class_acc:.3f}" + (f" (n={n_new})" if n_new is not None else "")
    print(f"  gate: {'ACCEPT' if res.accept else 'REJECT'} ({res.reason}) | max forgetting {res.max_forgetting:+.3f} "
          f"on {worst_name} | avg acc {res.avg_old:.3f} -> {res.avg_new:.3f} "
          f"(drop {res.avg_drop:+.3f}, old-only drop {res.old_only_drop:+.3f}){new_info}")
    for c, f in sorted(res.forgetting.items()):
        n = res.support.get(c, 0)
        tag = f" (ignored, n={n})" if c in res.ignored else f" (n={n})"
        print(f"    {class_names[c]:<30s} acc {res.acc_old_per_class.get(c, 0):.3f} -> "
              f"{res.acc_new_per_class.get(c, 0):.3f} | forgetting {f:+.3f}{tag}")


# ----------------------------------------------------------------------------
# Orchestration: one episode = detect -> stream rule -> update -> gate -> commit/discard
# ----------------------------------------------------------------------------
@dataclass
class EpisodeLog:
    name: str
    true_attack: str
    n_stream: int
    n_flagged: int
    kept_runs: int
    discarded_runs: int
    discarded_packets: int
    n_collected: int
    purity: Optional[float] = None
    gate: Optional[GateResult] = None
    accepted: bool = False
    heldout_before_unknown_rate: float = float("nan")
    heldout_after_unknown_rate: float = float("nan")
    heldout_routed_rate: float = 0.0
    notes: List[str] = field(default_factory=list)
    collection: dict = field(default_factory=dict)
    new_label: Optional[int] = None


def learn_candidate(model, memory: MemoryModule, X_new: np.ndarray, class_names: List[str], cfg: UpdateConfig,
                    name: str, gate_min_support: int = 20, drop_mode: str = "all", scorer=None,
                    min_samples: int = 100, gate_mode: str = "strict", min_new_acc: float = 0.50):
    """Update + gate + commit for an already collected candidate class. Returns (model, gate result, accepted).
    Fewer than `min_samples` rows -> a synthetic REJECT result and nothing is learned (run_episode normally stops earlier, with log.gate = None).
    If `scorer` (a fitted scorers.HybridScorer / FeatureScorer) is given, it is refreshed in place on ACCEPT only:
    the backbone changed, so every class's bank features and every threshold are recomputed, and the new class gets its own bank."""
    req_samples = max(2, min_samples)
    if len(X_new) < req_samples:
        acc_old_map = per_class_accuracy(model, memory.vd1)
        support = {int(c): int((memory.vd1[1] == c).sum()) for c in np.unique(memory.vd1[1])}
        eligible_accs = [acc_old_map[c] for c in acc_old_map if support.get(c, 0) >= gate_min_support]
        avg_old = float(np.mean(eligible_accs)) if eligible_accs else (
            float(np.mean(list(acc_old_map.values()))) if acc_old_map else 0.0
        )
        res = GateResult(
            accept=False,
            forgetting={c: 0.0 for c in acc_old_map},
            max_forgetting=0.0,
            worst_class=None,
            avg_old=avg_old,
            avg_new=avg_old,
            avg_drop=0.0,
            old_only_drop=0.0,
            new_class_acc=None,
            acc_old_per_class=acc_old_map,
            acc_new_per_class=dict(acc_old_map),
            support=support,
            ignored=sorted(c for c in acc_old_map if support.get(c, 0) < gate_min_support),
            reason=f"reject: too few collected packets ({len(X_new)} < {req_samples})",
            gate_mode=gate_mode,
            min_new_acc=min_new_acc,
        )
        print_gate(res, class_names + [name])
        return model, res, False

    new_label = n_outputs(model)
    X_tr, vd_new = memory.split_new_class(X_new, new_label)
    print(f"  split: train {len(X_tr)} | val {len(vd_new[0])} (of {len(X_new)} collected)")
    model_u = incremental_update(model, X_tr, memory.ild1, new_label, cfg, seed=memory.seed)
    res = gate(model, model_u, memory.vd1, vd_new, min_support=gate_min_support, drop_mode=drop_mode,
               gate_mode=gate_mode, min_new_acc=min_new_acc)
    print_gate(res, class_names + [name])
    if res.accept:
        memory.commit_new_class(X_tr, vd_new, new_label)
        class_names.append(name)
        if scorer is not None:
            if memory.bank_X is None:
                raise RuntimeError("memory has no scorer bank; build it with MemoryModule.build")
            scorer.refresh(model_u, memory.bank_X, memory.bank_y, memory.cal_X)
            msg = (f"  scorer refreshed: {len(scorer.thr)} classes; class {new_label} has "
                   f"{int((memory.bank_y == new_label).sum())} bank rows")
            pv = getattr(scorer, "pred_val", None)             # HybridScorer keeps the validation predictions
            if pv is not None:
                n_pv = int((pv == new_label).sum())
                msg += f", {n_pv} validation rows predicted as it ({'own' if n_pv >= scorer.min_val else 'pooled'} threshold)"
            print(msg)
        return model_u, res, True
    return model, res, False         # discard theta_u and the collected samples

def episode_row(log: EpisodeLog, new_label: Optional[int] = None, **ctx) -> dict:
    """ctx: seed, scorer, rule, k, W, cap, source ('pseudo' | 'real'), coverage.
    new_label: len(class_names) captured in run_episode BEFORE learn_candidate (the new class's index)."""
    row = dict(ctx, name=log.name, true_attack=log.true_attack, n_stream=log.n_stream,
               n_flagged=log.n_flagged, n_collected=log.n_collected,
               heldout_before=log.heldout_before_unknown_rate,
               heldout_after=log.heldout_after_unknown_rate,
               heldout_routed=log.heldout_routed_rate)
    row.update({f"col_{k}": v for k, v in log.collection.items() if k != "extra"})
    g = log.gate
    row["gate_attempted"] = g is not None                    # False: stopped before the gate (too few packets), NOT a rejection
    if g is not None:
        row.update(
            gate_mode=g.gate_mode, min_new_acc=g.min_new_acc,
            gate_accept=g.accept,
            gate_reason=g.reason,
            gate_new_class_acc=g.new_class_acc,            # measured on the buffer's own validation slice
            gate_max_forgetting=g.max_forgetting,
            gate_worst_class=g.worst_class,
            gate_avg_old=g.avg_old, gate_avg_new=g.avg_new,
            gate_avg_drop=g.avg_drop, gate_old_only_drop=g.old_only_drop,
            gate_n_ignored=len(g.ignored),                  # old classes skipped for low support
            gate_new_support=g.support.get(new_label) if new_label is not None else None,
        )
    row["notes"] = "; ".join(log.notes)
    return row

def run_episode(model, memory: MemoryModule, X_stream: np.ndarray, t: float, class_names: List[str],
                cfg: UpdateConfig, min_run: int = 4, true_names: Optional[np.ndarray] = None,
                gate_min_support: int = 20, temperature: float = 1.0, drop_mode: str = "all",
                true_attack: str = "",
                collect_rule: str = "run4", window: int = 30, min_flags: int = 6,
                cap: int = 320, min_samples: int = 100, scorer=None,
                gate_mode: str = "strict", min_new_acc: float = 0.50):
    """class_names is extended in place when an update is accepted. `scorer` is refreshed in place on ACCEPT (see learn_candidate)."""
    name = f"Unknown-{sum(n.startswith('Unknown-') for n in class_names) + 1}"

    if collect_rule == "window":
        collected, flags, col = collect_unknown_window(model, X_stream, t, window, min_flags,
                                                       temperature=temperature)
        idx_raw = np.array(collected, dtype=np.int64)
        kept, disc_runs, disc_pkts = col.trigger_episodes, 0, 0      # see note 3
    else:
        runs, flags, col = collect_unknown_runs(model, X_stream, t, min_run, temperature=temperature)
        idx_raw = np.array([i for r in runs for i in r], dtype=np.int64)
        kept, disc_runs, disc_pkts = col.kept_runs, col.discarded_runs, col.discarded_packets

    idx = idx_raw[:cap]                                  # stream order; see note 1
    log = EpisodeLog(name, true_attack, len(X_stream), int(flags.sum()), kept,
                     disc_runs, disc_pkts, len(idx))

    if true_names is not None:
        is_att = (np.asarray(true_names) == true_attack)
        rep = window_collection_report(idx_raw, col, is_att, cap=cap, rule=collect_rule)
        log.collection = asdict(rep)                     # logged BEFORE update and gate
        print(f"[{name}] rule={rep.rule} stream {len(X_stream)} | flagged {log.n_flagged} | "
              f"windows {rep.windows_triggered} (episodes {rep.trigger_episodes}, spurious {rep.spurious_windows}) | "
              f"raw {rep.raw_eligible} -> buffer {rep.buffer_size} | "
              f"purity(target) {rep.buffer_purity:.3f} | attack share {rep.attack_share_raw:.3f}")
        vals, counts = np.unique(true_names[idx], return_counts=True) if len(idx) else ([], [])
        if len(idx):
            log.purity = float(counts.max() / counts.sum())          # old majority-class purity, kept for continuity
    else:
        print(f"[{name}] stream {len(X_stream)} | flagged {log.n_flagged} | raw {len(idx_raw)} -> buffer {len(idx)}")

    req_samples = max(2, min_samples)                    # same for both collection rules; checked on the capped buffer
    if len(idx) < req_samples:
        log.notes.append("too few collected packets, nothing learned")     # log.gate stays None: not attempted, not rejected
        print(f"  too few collected packets ({len(idx)} < {req_samples}), nothing learned")
        return model, log
    new_label = len(class_names)
    model, log.gate, log.accepted = learn_candidate(
        model, memory, X_stream[idx], class_names, cfg, name,
        gate_min_support=gate_min_support, drop_mode=drop_mode, scorer=scorer,
        min_samples=min_samples, gate_mode=gate_mode, min_new_acc=min_new_acc,
    )
    log.new_label = new_label if log.accepted else None
    return model, log


def benign_negative_test(model, memory: MemoryModule, X_benign: np.ndarray, class_names: List[str],
                         cfg: UpdateConfig, gate_min_support: int = 20, drop_mode: str = "all",
                         min_samples: int = 2, gate_mode: str = "strict", min_new_acc: float = 0.50) -> GateResult:
    """Feed BENIGN rows as if they were a new attack. Expected: REJECT. Memory and model are never changed.
    No scorer is passed on purpose: this test must never touch the real scorer."""
    print("[benign negative test]")
    mem = copy.deepcopy(memory)
    names = list(class_names)
    _, res, _ = learn_candidate(model, mem, X_benign, names, cfg, "Fake-BENIGN",
                                gate_min_support=gate_min_support, drop_mode=drop_mode,
                                min_samples=min_samples, gate_mode=gate_mode, min_new_acc=min_new_acc)
    return res

# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def main():

    global detect_unknown
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--weights", default=None, help="checkpoint to load; default <out>/weights/<model>_seed<seed>[_dedup].pt")
    ap.add_argument("--seed", type=int, default=sk.SEED)
    ap.add_argument("--coverage", type=float, default=0.95, help="share of known val rows above t")
    ap.add_argument("--sweep", default=None, help="comma-separated coverages to sweep in week 3 (e.g. 0.80,0.90,0.95,0.99)")
    ap.add_argument("--temp-scale", action="store_true", help="fit temperature T on known validation logits via NLL")
    ap.add_argument("--min-run", type=int, default=4)
    ap.add_argument("--stream-frac", type=float, default=0.60, help="share of each unknown class used as stream")
    ap.add_argument("--benign-block", type=int, default=300, help="BENIGN rows before and after each attack block")
    ap.add_argument("--scorer", choices=["softmax", "knn", "kmeans", "hybrid"], default="softmax")
    ap.add_argument("--knn-k", type=int, default=5)
    ap.add_argument("--n-centroids", type=int, default=8)
    dedup_group = ap.add_mutually_exclusive_group()
    dedup_group.add_argument("--dedup", action="store_true", help="C1 offline strict-majority payload conflict cleaning")
    dedup_group.add_argument("--dedup-known", action="store_true", help="C1 offline strict-majority payload conflict cleaning (known classes only)")
    ap.add_argument("--independent-episodes", action="store_true",
                help="each unknown class starts from the original model/memory (clean ablation)")
    ap.add_argument("--vd-min", type=int, default=30, help="minimum VD1 rows per old class")
    ap.add_argument("--vd-new-frac", type=float, default=0.20, help="validation fraction held out for a new class")
    ap.add_argument("--vd-new-min", type=int, default=50, help="minimum validation rows held out for a new class")
    ap.add_argument("--min-samples", type=int, default=None,
                    help="minimum collected unknown packets before updating (default: 100, or 16 in --smoke)")
    ap.add_argument("--gate-mode", choices=["strict", "standard"], default="strict",
                    help="'strict' judges old classes alone and requires new_class_acc >= --min-new-acc; 'standard' = combined drop (paper)")
    ap.add_argument("--min-new-acc", type=float, default=0.50,
                    help="minimum new-class validation accuracy required in strict gate mode")
    ap.add_argument("--gate-min-support", type=int, default=30, help="minimum VD1 support for a class to decide gate")
    ap.add_argument("--drop-mode", choices=["all", "old"], default="all",
                    help="'all' includes new class in avg_new; 'old' computes drop over old classes only")
    ap.add_argument("--wa-gamma", type=float, default=0.83)
    ap.add_argument("--new-class-cap", type=int, default=320)
    ap.add_argument("--dump", default=None, help="optional path to write full JSON experiment dump")
    ap.add_argument("--no-log", action="store_true", help="do not append to results.md")
    ap.add_argument("--who", default="unknown")
    ap.add_argument("--smoke", action="store_true")

    ap.add_argument("--collect-rule", choices=["run4", "window"], default="run4")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--W", type=int, default=30)
    ap.add_argument("--cap", type=int, default=320)
    ap.add_argument("--split-mode", choices=sk.SPLIT_MODES, default="row",
                    help="row = stratified row split (old behaviour); group = identical payloads never cross splits")
    ap.add_argument("--group-key", choices=sk.GROUP_KEYS, default="exact",
                    help="with --split-mode group: exact = identical payload bytes; canonical = also merge DoS templates")
    ap.add_argument("--extra-feats", default="",
                    help="comma list from ttl,len,proto,iat appended after the 1500 payload bytes (default: none)")
    args = ap.parse_args()

    out = sk.SMOKE_DIR if args.smoke else "."
    os.makedirs(out, exist_ok=True)
    sk.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.dedup:
        suffix = "_dedup"
    elif args.dedup_known:
        suffix = "_kdedup"
    else:
        suffix = ""
    suffix += sk.run_suffix(args.split_mode, args.group_key, args.extra_feats)   # '' for row + payload only
    
    rule_tag = f"run{args.min_run}" if args.collect_rule == "run4" else f"win{args.k}of{args.W}"
    ep_rows = []
    # ---- data (same path as skeleton.py, plus optional C1 dedup) ----
    X, labels = sk.load_sample(extra_feats=args.extra_feats)
    print(f"input width {X.shape[1]} (payload {sk.N_BYTES} + extra {X.shape[1] - sk.N_BYTES})")
    if args.smoke:
        X, labels = sk.smoke_subsample(X, labels, seed=args.seed)
    dedup_stats = None
    if args.dedup:
        X, labels, dedup_stats = resolve_payload_conflicts(X, labels)
        print_dedup_stats(dedup_stats)
    elif args.dedup_known:
        X, labels, dedup_stats = resolve_payload_conflicts_known_only(X, labels, sk.UNKNOWN_KEYS)
        print_dedup_stats(dedup_stats)
        assert (labels == "DoS Hulk").sum() == 10000, "unknown rows were modified"
    (Xk, lk), (Xu, lu) = sk.split_known_unknown(X, labels)
    label_map = sk.build_label_map(lk, os.path.join(out, sk.LABEL_MAP_PATH))
    class_names = sk.class_names(label_map)
    yk = np.array([label_map[l] for l in lk], dtype=np.int64)
    sp_path = os.path.join(out, f"splits_seed{args.seed}{suffix}.npz")
    split_kw = dict(split_mode=args.split_mode, X=Xk, group_key=args.group_key)
    try:
        sp = sk.load_or_make_splits(yk, lk, args.seed, sp_path, reuse=not args.smoke, **split_kw)
    except RuntimeError:
        sp = sk.load_or_make_splits(yk, lk, args.seed, sp_path, reuse=False, **split_kw)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    print(f"known split ({args.split_mode}): train {len(tr)}, val {len(va)}, test {len(te)}")
    print(sk.split_table(yk, sp, class_names))
    hk = row_hashes(Xk)                       # hash of every known row, post-cleaning
    train_hashes = set(hk[tr])                # payloads the model trained on
    seen = np.array([h in train_hashes for h in hk[te]])   # True = payload seen in train
    # ---- closed-set model ----
    tag = f"{args.model}_seed{args.seed}{suffix}"
    ckpt = args.weights or os.path.join(out, sk.WEIGHTS_DIR, f"{tag}.pt")
    model = sk.build_model(args.model, len(class_names), input_dim=Xk.shape[1])
    need_train = not os.path.exists(ckpt)
    if not need_train and args.dedup and os.path.exists(sp_path):
        if os.path.getmtime(sp_path) > os.path.getmtime(ckpt):
            need_train = True
    if not need_train:
        model.load_state_dict(torch.load(ckpt))
        print(f"loaded {ckpt}")
    else:
        print(f"{ckpt} not found or outdated -> training")
        epochs = sk.SMOKE_EPOCHS if args.smoke else sk.EPOCHS
        sk.fit(model, sk.make_loader(Xk[tr], yk[tr], True), sk.make_loader(Xk[va], yk[va], False), tag, epochs,
               weights_dir=os.path.join(out, sk.WEIGHTS_DIR))

    # ---- week 3: optional temperature scaling + threshold + detection report ----
    unknown_sets = {}
    for key in UNKNOWN_ORDER:
        name = next(n for n in sorted(set(lu)) if key in n.lower())
        unknown_sets[name] = Xu[lu == name]

    temperature = fit_temperature(model, Xk[va], yk[va]) if args.temp_scale else 1.0
    if args.temp_scale:
        print(f"fitted temperature on validation set: T = {temperature:.4f}")

    sweep_reports = {}
    if args.sweep:
        for cov_str in args.sweep.split(","):
            cov = float(cov_str.strip())
            t_cov = calibrate_threshold(model, Xk[va], cov, temperature=temperature)
            sweep_reports[str(cov)] = unknown_detection_report(
                model, t_cov, Xk[te], yk[te], unknown_sets, class_names, temperature=temperature
            )
        print("week 3 sweep:", json.dumps(sweep_reports, indent=2))

    t = calibrate_threshold(model, Xk[va], args.coverage, temperature=temperature)
    rep = unknown_detection_report(model, t, Xk[te], yk[te], unknown_sets, class_names, temperature=temperature)
    print("week 3:", json.dumps(rep, indent=2))


    hu = row_hashes(Xu)
    known_all    = set(hk)           # cleaned known rows, all splits
    known_train  = set(hk[tr])       # training split only
    shared_all   = np.array([h in known_all   for h in hu])
    shared_train = np.array([h in known_train for h in hu])

    kk = canon_keys(Xk)
    ku = canon_keys(Xu)
    known_keys = set(kk)
    shared_key = np.array([k in known_keys for k in ku])
    lu_arr = np.asarray(lu)
    print("shared by C1 key:", {c: int((shared_key & (lu_arr == c)).sum()) for c in sorted(set(lu_arr))})
    rows = []

    for cov in (0.80, 0.90, 0.95, 0.99):
        t_c = calibrate_threshold(model, Xk[va], cov, temperature=temperature)
        conf_u, pred_u, flag_u = detect_unknown(model, Xu, t_c, temperature=temperature)
        print(f"\ncoverage {cov}  t={t_c:.4f}")
        for cls in sorted(set(lu_arr)):
            allc = lu_arr == cls
            print(f"  {cls}: all n={allc.sum()} flag={flag_u[allc].mean():.4f}")
            for grp, m in [("shared", shared_all), ("distinct", ~shared_all),
                           ("shared(train only)", shared_train),("shared(C1 key)", shared_key), ("distinct(C1 key)", ~shared_key)]:
                sel = allc & m
                rate = flag_u[sel].mean() if sel.any() else float("nan")
                rows.append(dict(seed=args.seed, coverage=cov, cls=cls, group=grp, n=int(sel.sum()), flag=rate))
                print(f"    {grp:20s} n={sel.sum():5d}  flag={rate:.3f}")

    flag_tag = sk.run_suffix(args.split_mode, args.group_key, args.extra_feats)   # '' for row + payload only
    pd.DataFrame(rows).to_csv(f"fix0_flag_split_seed{args.seed}{flag_tag}.csv", index=False)
    # routing at coverage args.coverage: which known class do unknown rows get predicted as?
    conf_u, pred_u, flag_u = detect_unknown(model, Xu, t, temperature=temperature)
    for cls in sorted(set(lu_arr)):
        for grp, m in [("shared", shared_all), ("distinct", ~shared_all)]:
            sel = (lu_arr == cls) & m
            if not sel.any():
                continue
            dist = np.bincount(pred_u[sel], minlength=len(class_names)) / sel.sum()
            top = np.argsort(-dist)[:4]
            print(cls, grp, sel.sum(), [(class_names[i], round(float(dist[i]), 3)) for i in top])
 #Testing function

    test_loader = sk.make_loader(Xk[te], yk[te], shuffle=False)

    p = sk.predict(model, test_loader)
    assert (p.y_true == yk[te]).all(), "test loader order does not match te"

    hk = row_hashes(Xk)
    train_hashes = set(hk[tr])
    seen = np.array([h in train_hashes for h in hk[te]])

    n_cls = len(class_names)
    for name, m in [("seen in train", seen), ("never seen in train", ~seen)]:
        if m.sum() == 0:
            print(name, "-> no rows"); continue
        yt, yp = p.y_true[m], p.y_pred[m]
        present = np.unique(yt)
        print(f"{name}: n={m.sum()} acc={(yt == yp).mean():.4f} "
              f"macro-F1={f1_score(yt, yp, labels=present, average='macro', zero_division=0):.4f}")
        print("  support per class:", dict(zip(class_names, np.bincount(yt, minlength=n_cls))))

    print(f"overall: acc={(p.y_true == p.y_pred).mean():.4f} "
          f"macro-F1={f1_score(p.y_true, p.y_pred, average='macro', zero_division=0):.4f}")


    # ---- week 4/5: memory, episodes, gate ----
    eff_min_samples = (16 if args.smoke else 100) if args.min_samples is None else args.min_samples
    memory = MemoryModule.build((Xk[tr], yk[tr]), (Xk[va], yk[va]), vd_min_per_class=args.vd_min, seed=args.seed,
                                vd_new_frac=args.vd_new_frac, vd_new_min=args.vd_new_min)
    print("memory:", memory.summary())
    benign_te = te[yk[te] == label_map[BENIGN_NAME]]
    cfg = UpdateConfig(wa_gamma=args.wa_gamma, new_class_cap=args.new_class_cap)
    if args.cap > cfg.new_class_cap:
        print(f"WARNING: --cap {args.cap} > new_class_cap {cfg.new_class_cap}; step 4 will still subsample")
    model0, memory0, names0 = copy.deepcopy(model), copy.deepcopy(memory), list(class_names)
    logs: List[EpisodeLog] = []
    stage_accuracies: List[Dict[str, float]] = []

    # Stage 0: initial known classes on VD1
    init_acc = per_class_accuracy(model, memory.vd1)
    stage_accuracies.append({
        "stage": "Initial (11 classes)",
        "avg_acc": float(np.mean(list(init_acc.values()))),
        "per_class": {class_names[c]: v for c, v in init_acc.items()},
    })

        # ---- week 6 step 1: detector used by the episode loop (the week 3 report and sweep above stay softmax) ----
    sc = scorer0 = None
    if args.scorer != "softmax":
        import scorers
        if temperature != 1.0:
            print(f"WARNING: --temp-scale fitted T={temperature:.4f}, but the '{args.scorer}' scorer ignores temperature")
        if args.scorer == "hybrid":
            sc = scorers.HybridScorer(target_fu=1 - args.coverage, k=args.knn_k)      # seed left at its default, as in real_unknown_eval.py
        else:
            sc = scorers.FeatureScorer(args.scorer, k=args.knn_k, n_centroids=args.n_centroids,
                                       centroid_overrides={label_map[BENIGN_NAME]: 32}, coverage=args.coverage)
        sc.fit(model, memory.bank_X, memory.bank_y, memory.cal_X)    # = Xk[tr], Xk[va] with the bank capped as in week 3
        set_active_scorer(args.scorer, sc)
        scorer0 = copy.deepcopy(sc)                                  # pristine copy for --independent-episodes
        if args.scorer == "hybrid":
            print(f"hybrid alpha={sc.alpha:.4f} softmax t={sc.t_soft:.4f}")
        print(f"episode detector: {args.scorer}")
        _, _, fl_va = detect_unknown(model, Xk[va], None)
        _, _, fl_te = detect_unknown(model, Xk[te], None)
        print(f"hybrid known false-unknown: val {fl_va.mean():.4f} (n={len(va)}) | test {fl_te.mean():.4f} (n={len(te)})")
        inv = {v: k for k, v in label_map.items()}
        for c in np.unique(yk[te]):
            m = yk[te] == c
            if m.sum() >= 20:
                print(f"    {inv[int(c)]:28s} test n={int(m.sum()):5d}  false-unknown {fl_te[m].mean():.3f}")


    for name, Xc in unknown_sets.items():
        if args.independent_episodes:
          model, memory, class_names = copy.deepcopy(model0), copy.deepcopy(memory0), list(names0)
          if scorer0 is not None:                       # an accepted episode refreshed the scorer in place: start from the pristine one
              sc = copy.deepcopy(scorer0)
              set_active_scorer(args.scorer, sc)

        n_stream = int(round(args.stream_frac * len(Xc)))
        X_attack, X_hold = Xc[:n_stream], Xc[n_stream:]            # keep file order: attacks arrive contiguously
        b1, b2 = (rng.choice(benign_te, size=min(args.benign_block, len(benign_te)), replace=False) for _ in range(2))
        X_stream = np.concatenate([Xk[b1], X_attack, Xk[b2]])
        truth = np.array([BENIGN_NAME] * len(b1) + [name] * len(X_attack) + [BENIGN_NAME] * len(b2))
        new_label = len(class_names) 
        _, _, before = detect_unknown(model, X_hold, t, temperature=temperature)
        model, log = run_episode(
            model, memory, X_stream, t, class_names, cfg, args.min_run, truth,
            gate_min_support=args.gate_min_support, temperature=temperature,
            drop_mode=args.drop_mode, true_attack=name,
            collect_rule=args.collect_rule, window=args.W, min_flags=args.k, cap=args.cap, scorer=sc,
            min_samples=eff_min_samples,
            gate_mode=args.gate_mode, min_new_acc=args.min_new_acc,
        )
        conf, pred, after_unknown = detect_unknown(model, X_hold, t, temperature=temperature)
        log.heldout_before_unknown_rate = float(before.mean()) if len(before) else float("nan")
        log.heldout_after_unknown_rate = float(after_unknown.mean()) if len(after_unknown) else float("nan")
        log.heldout_routed_rate = float((pred == n_outputs(model) - 1).mean()) if (log.accepted and len(pred)) else 0.0
        print(f"  held-out {name}: flagged unknown before {log.heldout_before_unknown_rate:.3f}, "
              f"after {log.heldout_after_unknown_rate:.3f}, "
              f"routed to {log.name if log.accepted else '-'} {log.heldout_routed_rate:.3f}")
        logs.append(log)
        ep_rows.append(episode_row(log, new_label=new_label, seed=args.seed, rule=args.collect_rule,
                               k=args.k, W=args.W, cap=args.cap, coverage=args.coverage,
                               independent=args.independent_episodes, source="real",
                               vd_new_frac=args.vd_new_frac, vd_new_min=args.vd_new_min, min_samples=eff_min_samples))
        cur_acc = per_class_accuracy(model, memory.vd1)
        stage_accuracies.append({
            "stage": f"After {name} ({log.name if log.accepted else 'rejected'})",
            "accepted": log.accepted,
            "avg_acc": float(np.mean(list(cur_acc.values()))),
            "per_class": {class_names[c]: v for c, v in cur_acc.items()},
        })
    mode_tag = "indep" if args.independent_episodes else "seq"
    gate_tag = f"g{args.gate_mode}-vd{int(round(args.vd_new_frac * 100))}-{args.vd_new_min}-min{eff_min_samples}"
    pd.DataFrame(ep_rows).to_csv(f"episodes_seed{args.seed}_{rule_tag}_cap{args.cap}_{mode_tag}_{gate_tag}{suffix}.csv", index=False)
    # random BENIGN test rows (preferably ones not used in the last stream) posing as a new attack
    if args.independent_episodes:
        neg_model, neg_memory, neg_names = model0, copy.deepcopy(memory0), list(names0)
    else:
        neg_model, neg_memory, neg_names = model, memory, class_names
    rest = np.setdiff1d(benign_te, np.concatenate([b1, b2]))
    pool = rest if len(rest) >= 2 * args.min_run else benign_te
    fake = rng.choice(pool, size=min(1000, len(pool)), replace=False)
    neg = benign_negative_test(neg_model, neg_memory, Xk[fake], neg_names, cfg,
                               gate_min_support=args.gate_min_support, drop_mode=args.drop_mode,
                               gate_mode=args.gate_mode, min_new_acc=args.min_new_acc)
    print(f"benign negative test -> {'ACCEPT (gate too loose!)' if neg.accept else 'REJECT (expected)'}")

    final_map = {n: i for i, n in enumerate(class_names)}
    with open(os.path.join(out, f"label_map_incremental{suffix}.json"), "w") as f:
        json.dump({"mapping": final_map, "true_source": {l.name: l.true_attack for l in logs if l.accepted}}, f, indent=2)

    if args.dump:
        os.makedirs(os.path.dirname(args.dump) or ".", exist_ok=True)
        dump_data = {
            "args": vars(args),
            "temperature": temperature,
            "threshold": t,
            "week3_report": rep,
            "week3_sweep": sweep_reports,
            "episodes": [asdict(l) for l in logs],
            "stage_accuracies": stage_accuracies,
            "benign_negative": asdict(neg),
            "final_class_names": class_names,
        }
        with open(args.dump, "w") as f:
            json.dump(dump_data, f, indent=2)
        print(f"saved experiment dump to {args.dump}")

    def _col_str(l):
        c = l.collection
        if not c:
            return ""
        return (f"buf {c['raw_eligible']}->{c['buffer_size']}, bufpur {c['buffer_purity']:.2f}, "
                f"share {c['attack_share_raw']:.2f}, windows {c['windows_triggered']}"
                f"/{c['trigger_episodes']}, spur {c['spurious_windows']}")

    ep_parts = []
    for l in logs:
        if l.gate:
            worst_n = class_names[l.gate.worst_class] if l.gate.worst_class is not None else "none"
            ep_parts.append(
                f"{l.true_attack}->{l.name if l.accepted else 'rejected'} "
                f"({_col_str(l)}, purity {l.purity:.3f}, maxFR {l.gate.max_forgetting:.3f} on {worst_n}, "
                f"drop {l.gate.avg_drop:.3f}, oldDrop {l.gate.old_only_drop:.3f}, "
                f"holdout unk {l.heldout_before_unknown_rate:.3f}->{l.heldout_after_unknown_rate:.3f}, "
                f"routed {l.heldout_routed_rate:.3f})"
            )
        else:
            ep_parts.append(f"{l.true_attack}: no update ({_col_str(l)})")
    if not args.smoke and not args.no_log:
        ep_parts = []
        for l in logs:
          if l.gate:
            worst_n = class_names[l.gate.worst_class] if l.gate.worst_class is not None else "none"
            ep_parts.append(
                f"{l.true_attack}->{l.name if l.accepted else 'rejected'} "
                f"({_col_str(l)}, purity {l.purity:.3f}, maxFR {l.gate.max_forgetting:.3f} on {worst_n}, "
                f"drop {l.gate.avg_drop:.3f}, oldDrop {l.gate.old_only_drop:.3f}, "
                f"holdout unk {l.heldout_before_unknown_rate:.3f}->{l.heldout_after_unknown_rate:.3f}, "
                f"routed {l.heldout_routed_rate:.3f})"
            )
          else:
            ep_parts.append(f"{l.true_attack}: no update ({_col_str(l)})")
        neg_worst = neg_names[neg.worst_class] if neg.worst_class is not None else "none"
        neg_str = (f"benign negative {'ACCEPT' if neg.accept else 'REJECT'} "
                   f"(maxFR {neg.max_forgetting:.3f} on {neg_worst}, drop {neg.avg_drop:.3f}, oldDrop {neg.old_only_drop:.3f})")
        sk.log_result(
            args.who,
            f"[W3-W6] pipeline {args.model}{suffix}, dedup={args.dedup}, seed={args.seed}, vd_min={args.vd_min}, "
            f"gate_min_support={args.gate_min_support}, drop_mode={args.drop_mode}, T={temperature:.3f}, "
            f"rule {rule_tag}, cap {args.cap}, independent={args.independent_episodes}, "
            f"split={args.split_mode}/{args.group_key}, feats={args.extra_feats or 'payload'}",
            "; ".join(ep_parts + [neg_str])
        )


if __name__ == "__main__":
    main()