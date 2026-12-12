# check_separability.py -- model-independent test (no pipeline, no checkpoint, writes no file).
# Question: is the data itself able to tell Hulk / slowloris apart from the known classes they get confused with,
# using the payload, the header columns, or both? A supervised classifier with labels is the most generous test there is:
#   - if even it cannot separate them, the DATASET is the limit (no detector or model can do better);
#   - if it can, the information exists and the limit is the known-only detection / collection approach, not the data.
# It also reports a learning curve, which answers "would more Hulk / slowloris lines help?".
#
#   py check_separability.py
#
# INPUT: capped_sample.pkl (the file written by your dataset script), read from the current folder.
#        Use --pkl PATH if it is elsewhere. Needs the columns: label, payload_byte_*, ttl, total_len, protocol, t_delta.
import argparse, hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

LEN_SCALE = 1500
IAT_LOG10_RANGE = (-6.0, 1.0)


def encode_header(df):
    """Same encoding as the pipeline's --extra-feats ttl,len,proto,iat (5 uint8 columns)."""
    cols = [df["ttl"].to_numpy(dtype=float).clip(0, 255),
            np.round(255 * df["total_len"].to_numpy(dtype=float).clip(0, LEN_SCALE) / LEN_SCALE)]
    p = df["protocol"]
    if pd.api.types.is_numeric_dtype(p):
        tcp, udp = p.eq(6).to_numpy(), p.eq(17).to_numpy()
    else:
        s = p.astype(str).str.strip().str.lower()
        tcp, udp = s.eq("tcp").to_numpy(), s.eq("udp").to_numpy()
    cols += [255.0 * tcp, 255.0 * udp]
    lo, hi = IAT_LOG10_RANGE
    t = np.nan_to_num(df["t_delta"].to_numpy(dtype=float), nan=0.0).clip(10 ** lo, 10 ** hi)
    cols.append(np.round(255 * (np.log10(t) - lo) / (hi - lo)))
    return np.stack(cols, axis=1).astype(np.uint8)


def payload_hash_ids(P):
    d = [hashlib.blake2b(np.ascontiguousarray(r).tobytes(), digest_size=8).digest() for r in P]
    return d, pd.factorize(pd.Series(d, dtype=object))[0]


def overlap(digests, mask_a, mask_b):
    """Fraction of class-A rows whose exact payload also occurs in class B, and the reverse."""
    da = [digests[i] for i in np.where(mask_a)[0]]; db = [digests[i] for i in np.where(mask_b)[0]]
    sa, sb = set(da), set(db)
    return float(np.mean([x in sb for x in da])), float(np.mean([x in sa for x in db]))


def auc_probe(X, y, groups, train_per_side, seed, test_size=0.3):
    """Group-disjoint split (identical payloads never straddle train/test). Returns test AUC or nan."""
    tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(X, y, groups))
    rng = np.random.default_rng(seed)
    keep = []
    for c in (0, 1):
        idx = tr[y[tr] == c]
        keep.append(rng.choice(idx, min(len(idx), train_per_side), replace=False))
    keep = np.concatenate(keep)
    if len(set(y[te])) < 2 or len(set(y[keep])) < 2:
        return float("nan")
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(X[keep], y[keep])
    return float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="capped_sample.pkl")
    ap.add_argument("--targets", default="DoS Hulk,DoS slowloris")
    ap.add_argument("--confusers", default="DoS Slowhttptest,DoS GoldenEye,BENIGN")
    ap.add_argument("--max-per-side", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    targets = [s.strip() for s in args.targets.split(",")]
    confusers = [s.strip() for s in args.confusers.split(",")]

    df = pd.read_pickle(args.pkl)
    pay_cols = sorted([c for c in df.columns if c.startswith("payload_byte_")], key=lambda c: int(c.rsplit("_", 1)[1]))
    df = df[df["label"].isin(targets + confusers)].reset_index(drop=True)
    P = df[pay_cols].to_numpy(dtype=np.uint8)
    H = encode_header(df)
    hist = np.stack([np.bincount(r, minlength=256) for r in P]).astype(np.float32) / P.shape[1]   # byte values, ignoring position
    feats = {"payload": P.astype(np.float32) / 255.0, "header": H.astype(np.float32) / 255.0,
             "payload+header": np.hstack([P, H]).astype(np.float32) / 255.0,
             "bytehist+header": np.hstack([hist, H.astype(np.float32) / 255.0])}
    digests, gid = payload_hash_ids(P)
    lab = df["label"].to_numpy()
    print("rows per class:", dict(pd.Series(lab).value_counts()), "\n")

    print("1) EXACT PAYLOAD OVERLAP (dataset fact, no model): share of class A rows whose payload also appears in class B")
    print(f"{'A (target)':16s} {'B (confuser)':18s} {'A in B':>8s} {'B in A':>8s}")
    for t in targets:
        for c in confusers:
            a, b = overlap(digests, lab == t, lab == c)
            print(f"{t:16s} {c:18s} {a:8.3f} {b:8.3f}")

    print("\n2) SUPERVISED PROBE, test AUC (0.5 = cannot tell apart, 1.0 = perfect), identical payloads kept on one side of the split")
    print(f"{'target':16s} {'versus':18s} " + " ".join(f"{k:>16s}" for k in feats))
    rng = np.random.default_rng(args.seed)
    for t in targets:
        hard = [c for c in confusers if c != "BENIGN"]
        for name, cs in [(c, [c]) for c in confusers] + ([("HARD (no BENIGN)", hard)] if len(hard) > 1 else []) + [("ALL confusers", confusers)]:
            it = np.where(lab == t)[0]; ic = np.where(np.isin(lab, cs))[0]
            it = rng.choice(it, min(len(it), args.max_per_side), replace=False)
            ic = rng.choice(ic, min(len(ic), args.max_per_side), replace=False)
            idx = np.concatenate([it, ic]); y = np.r_[np.ones(len(it)), np.zeros(len(ic))].astype(int)
            res = [auc_probe(F[idx], y, gid[idx], args.max_per_side, args.seed) for F in feats.values()]
            print(f"{t:16s} {name:18s} " + " ".join(f"{r:16.3f}" for r in res))

    hard = [c for c in confusers if c != "BENIGN"] or confusers
    print(f"\n3) LEARNING CURVE (payload+header, versus the HARD confusers {hard}, BENIGN excluded): does more training data help?")
    sizes = [250, 1000, 3000]
    print(f"{'target':16s} " + " ".join(f"{('train/side=' + str(s)):>16s}" for s in sizes))
    for t in targets:
        it = np.where(lab == t)[0]; ic = np.where(np.isin(lab, hard))[0]
        it = rng.choice(it, min(len(it), max(sizes) * 2), replace=False)
        ic = rng.choice(ic, min(len(ic), max(sizes) * 2), replace=False)
        idx = np.concatenate([it, ic]); y = np.r_[np.ones(len(it)), np.zeros(len(ic))].astype(int)
        res = [auc_probe(feats["payload+header"][idx], y, gid[idx], s, args.seed) for s in sizes]
        print(f"{t:16s} " + " ".join(f"{r:16.3f}" for r in res))

    print("\nHow to read: overlap near 1 means the data itself contains the same payload under both labels, so payload alone cannot "
          "separate them. A high probe AUC means the information exists. A flat learning curve means more lines will not help.")


if __name__ == "__main__":
    main()
