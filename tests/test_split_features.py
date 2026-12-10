"""Task 2: group split (no payload in two splits), extra header/time features, dynamic MLP input.
Run: python -m pytest -q tests/test_split_features.py"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import skeleton as sk                                                   # noqa: E402
from preprocess import payload_group_keys, resolve_payload_conflicts    # noqa: E402


def _toy(seed=0, n_cls=3, groups_per_cls=40):
    """Rows of n_cls classes; each class has groups of random size (1..20 identical rows)."""
    rng = np.random.default_rng(seed)
    y, g = [], []
    for c in range(n_cls):
        for j in range(groups_per_cls):
            k = int(rng.integers(1, 21))
            y += [c] * k
            g += [f"c{c}g{j}"] * k
    return np.array(y), np.array(g)


def test_row_mode_unchanged():
    y, _ = _toy()
    tr, va, te = sk.make_splits(y, 42)
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr0, tmp = train_test_split(idx, test_size=sk.HOLDOUT_FRAC, stratify=y, random_state=42)
    va0, te0 = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=42)
    assert (tr == tr0).all() and (va == va0).all() and (te == te0).all()


def test_fingerprint_row_unchanged():
    lk = ["BENIGN", "DDoS", "BENIGN"]
    h = hashlib.sha1()
    h.update("\n".join(lk).encode())
    h.update(f"|holdout={sk.HOLDOUT_FRAC}|seed=42".encode())
    assert sk.fingerprint(lk, 42) == h.hexdigest()[:16]              # old split files still load
    assert sk.fingerprint(lk, 42, "group", "exact") != sk.fingerprint(lk, 42)


def test_group_split_keeps_groups_together_and_balanced():
    y, g = _toy()
    tr, va, te = sk.make_splits(y, 42, groups=g, split_mode="group")
    assert len(tr) + len(va) + len(te) == len(y)
    assert not (set(g[tr]) & set(g[te])) and not (set(g[tr]) & set(g[va])) and not (set(g[va]) & set(g[te]))
    for c in range(3):
        n = np.array([(y[s] == c).sum() for s in (tr, va, te)])
        assert (n > 0).all()
        assert 0.60 < n[0] / n.sum() < 0.80


def test_group_split_is_deterministic():
    y, g = _toy()
    a = sk.make_splits(y, 7, groups=g, split_mode="group")
    b = sk.make_splits(y, 7, groups=g, split_mode="group")
    assert all((x == z).all() for x, z in zip(a, b))


def test_single_group_class_is_reported_not_forced(capsys):
    y, g = _toy()
    y = np.concatenate([y, np.full(50, 3)])
    g = np.concatenate([g, np.array(["one_payload"] * 50)])
    tr, va, te = sk.make_splits(y, 42, groups=g, split_mode="group")
    assert (y[tr] == 3).sum() == 50 and (y[te] == 3).sum() == 0
    assert "WARNING group split: class 3" in capsys.readouterr().out


def test_group_mode_needs_groups():
    y, _ = _toy()
    with pytest.raises(ValueError):
        sk.make_splits(y, 42, split_mode="group")


def test_group_keys_use_payload_only():
    rng = np.random.default_rng(0)
    p = rng.integers(0, 256, (1, 1500), dtype=np.uint8)
    X = np.concatenate([np.repeat(p, 2, axis=0), np.array([[62, 10], [128, 200]], dtype=np.uint8)], axis=1)
    k = payload_group_keys(X, "exact")
    assert k[0] == k[1]                                               # same payload, different header bytes


def test_canonical_merges_hulk_template_exact_does_not():
    def pkt(token):
        b = (f"GET /?{token}={token} HTTP/1.1\r\nAccept-Encoding: identity\r\nHost: 205.174.165.68\r\n"
             f"Keep-Alive: 115\r\n").encode()
        return np.frombuffer(b.ljust(1500, b"\0"), dtype=np.uint8)
    X = np.stack([pkt("ABC"), pkt("XYZ")])
    assert payload_group_keys(X, "canonical")[0] == payload_group_keys(X, "canonical")[1]
    assert payload_group_keys(X, "exact")[0] != payload_group_keys(X, "exact")[1]


def test_dedup_ignores_extra_columns():
    rng = np.random.default_rng(1)
    P = rng.integers(0, 256, (6, 1500), dtype=np.uint8)
    P[3] = P[0]                                                       # same payload, two labels
    labels = np.array(["A", "A", "B", "B", "B", "C"])
    _, kept_plain, _ = resolve_payload_conflicts(P, labels)
    extra = rng.integers(0, 256, (6, 5), dtype=np.uint8)              # header bytes all different
    Xw, kept_wide, _ = resolve_payload_conflicts(np.concatenate([P, extra], axis=1), labels)
    assert list(kept_plain) == list(kept_wide) and Xw.shape[1] == 1505


def test_encode_extra_features_values():
    df = pd.DataFrame({"ttl": [62, 128, 255], "total_len": [750, 3000, 0],
                       "protocol": ["tcp", "udp", "tcp"], "t_delta": [1e-4, -1e-5, 100.0]})
    E = sk.encode_extra_features(df, "ttl,len,proto,iat")
    assert E.dtype == np.uint8 and E.shape == (3, 5)
    assert list(E[:, 0]) == [62, 128, 255]                            # ttl / 255
    assert list(E[:, 1]) == [128, 255, 0]                             # min(len,1500)/1500
    assert list(E[:, 2]) == [255, 0, 255] and list(E[:, 3]) == [0, 255, 0]   # tcp, udp
    assert list(E[:, 4]) == [73, 0, 255]                              # log10(t_delta) in 1us..10s
    assert sk.encode_extra_features(df, "").shape == (3, 0)


def test_parse_extra_feats():
    assert sk.parse_extra_feats("iat, TTL") == ("ttl", "iat")
    assert sk.parse_extra_feats(None) == ()
    with pytest.raises(ValueError):
        sk.parse_extra_feats("ttl,flags")


def test_run_suffix():
    assert sk.run_suffix() == ""
    assert sk.run_suffix("group", "exact") == "_grp"
    assert sk.run_suffix("group", "canonical", "len,ttl") == "_grpcanon_xttl-len"


def test_mlp_dynamic_input_dim():
    m = sk.build_model("mlp", 11, input_dim=1505)
    assert m(torch.rand(4, 1505)).shape == (4, 11)
    m0 = sk.build_model("mlp", 11)                                    # default unchanged
    assert m0.backbone[0].in_features == 1500