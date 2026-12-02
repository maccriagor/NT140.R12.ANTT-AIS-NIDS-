# diagnostic.py  -- Week 3 step 1: separability diagnostic (no training, no tuning)
import argparse, hashlib
import os
import pipeline as pl   # resolve_payload_conflicts*, print_dedup_stats; adjust if they live in preprocess.py
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import skeleton as sk

def get_suffix(args):
    # GUESS: confirm against pipeline.main(). Your log tag "mlp_kdedup" suggests this.
    if args.dedup_known: return "_kdedup"
    if args.dedup:       return "_dedup"
    return ""

def load_everything(args):
    out = args.out
    suffix = args.suffix or get_suffix(args)

    # ---- data: identical to pipeline.main() ----
    X, labels = sk.load_sample()
    if args.dedup:
        X, labels, st = pl.resolve_payload_conflicts(X, labels)
    elif args.dedup_known:
        X, labels, st = pl.resolve_payload_conflicts_known_only(X, labels, sk.UNKNOWN_KEYS)
        assert (labels == "DoS Hulk").sum() == 10000, "unknown rows were modified"
    (Xk, lk), (Xu, lu) = sk.split_known_unknown(X, labels)
    label_map = sk.build_label_map(lk, os.path.join(out, sk.LABEL_MAP_PATH))
    yk = np.array([label_map[l] for l in lk], dtype=np.int64)
    sp_path = os.path.join(out, f"splits_seed{args.seed}{suffix}.npz")
    sp = sk.load_or_make_splits(yk, lk, args.seed, sp_path, reuse=True)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    C = len(label_map)

    # ---- unknown sets, episode order, file order kept inside each class ----
    unk = {}
    for key in ["hulk", "bot", "slowloris"]:
        m = np.array([key in str(l).lower() for l in lu])
        name = str(np.unique(np.asarray(lu)[m])[0])
        unk[name] = Xu[m]

    # ---- checkpoint: no retraining ----
    ck = os.path.join(out, "weights", f"{args.model}_seed{args.seed}{suffix}.pt")
    model = sk.build_model(args.model, C)
    sd = torch.load(ck, map_location="cpu")
    model.load_state_dict(sd.get("state_dict", sd) if isinstance(sd, dict) else sd)
    model.eval()

    # ---- sanity check: must reproduce the Fix 0 closed-set number ----
    _, L = get_outputs(model, Xk[te])
    acc = (L.argmax(1).numpy() == yk[te]).mean()
    print(f"sanity: closed-set test acc = {acc:.4f} on {len(te)} rows (expect ~0.9927)")
    return model, C, Xk[tr], yk[tr], Xk[va], Xk[te], yk[te], unk

@torch.no_grad()
def get_outputs(model, X, bs=2048):
    model.eval(); F, L = [], []
    for i in range(0, len(X), bs):
        f = model.backbone(sk.to_input(torch.from_numpy(X[i:i+bs])))
        F.append(f); L.append(model.head(f))
    return torch.cat(F).double(), torch.cat(L).double()

# ---- scores: HIGHER = MORE UNKNOWN ----
def s_softmax(L):  return -torch.softmax(L, 1).max(1).values
def s_maxlogit(L): return -L.max(1).values
def s_energy(L):   return -torch.logsumexp(L, 1)

def fit_maha(F, y, C, shrink=0.01):
    mus = torch.stack([F[y == c].mean(0) for c in range(C)])
    d = F - mus[torch.as_tensor(y)]
    cov = d.T @ d / len(F)
    cov += shrink * torch.trace(cov) / cov.shape[0] * torch.eye(cov.shape[0], dtype=cov.dtype)
    return mus, torch.linalg.inv(cov)       # shrinkage handles dead/constant ReLU units

def s_maha(F, mus, P, bs=4096):
    out = []
    for i in range(0, len(F), bs):
        d = F[i:i+bs, None, :] - mus[None]
        out.append(torch.einsum('ncd,de,nce->nc', d, P, d).min(1).values)
    return torch.cat(out)

def s_knn(F, bank, k=5, bs=2048):
    F = torch.nn.functional.normalize(F, dim=1)
    out = []
    for i in range(0, len(F), bs):
        out.append(torch.cdist(F[i:i+bs], bank).topk(k, largest=False).values[:, -1])
    return torch.cat(out)

# ---- metrics ----
def metrics(s_known, s_unk):
    y = np.r_[np.zeros(len(s_known)), np.ones(len(s_unk))]
    s = np.r_[np.asarray(s_known), np.asarray(s_unk)]
    fpr, tpr, _ = roc_curve(y, s)
    return roc_auc_score(y, s), float(np.interp(0.05, fpr, tpr))

def shared_mask(X_unknown, X_known_all):
    h = lambda r: hashlib.blake2b(r.tobytes(), digest_size=8).digest()
    known = {h(r) for r in X_known_all}
    return np.array([h(r) in known for r in X_unknown])

# ---- oracle: upper bound only, never used to choose t or the scorer ----
def oracle_scores(F_va, F_te, F_unk, n_train=500, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(F_unk)); tr, ev = idx[:n_train], idx[n_train:]
    Xp = np.r_[F_va.numpy(), F_unk[tr].numpy()]
    yp = np.r_[np.zeros(len(F_va)), np.ones(len(tr))]
    sc = StandardScaler().fit(Xp)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xp), yp)
    f = lambda A: clf.decision_function(sc.transform(A.numpy()))
    return f(F_te), f(F_unk[ev]), ev          # ev = evaluation indices into the unknown set

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--out", default=".")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--dedup-known", dest="dedup_known", action="store_true")
    args = ap.parse_args()
    model, C, X_tr, y_tr, X_va, X_te, y_te, unk = load_everything(args)

    F_tr, _ = get_outputs(model, X_tr); F_va, _ = get_outputs(model, X_va)
    F_te, L_te = get_outputs(model, X_te)
    mus, P = fit_maha(F_tr, y_tr, C)
    bank = torch.nn.functional.normalize(
        F_tr[np.random.default_rng(0).choice(len(F_tr), min(20000, len(F_tr)), replace=False)], dim=1)
    X_known_all = np.concatenate([X_tr, X_va, X_te])

    known = {"softmax": s_softmax(L_te), "maxlogit": s_maxlogit(L_te), "energy": s_energy(L_te),
             "mahalanobis": s_maha(F_te, mus, P), "knn": s_knn(F_te, bank)}
    rows = []
    for name, Xu in unk.items():
        F_u, L_u = get_outputs(model, Xu)
        sh = shared_mask(Xu, X_known_all)
        unk_s = {"softmax": s_softmax(L_u), "maxlogit": s_maxlogit(L_u), "energy": s_energy(L_u),
                 "mahalanobis": s_maha(F_u, mus, P), "knn": s_knn(F_u, bank)}
        o_known, o_unk, ev = oracle_scores(F_va, F_te, F_u)
        unk_s["ORACLE"], known["ORACLE"] = o_unk, o_known
        masks = {"all": np.ones(len(Xu), bool), "shared": sh, "distinct": ~sh}
        for sname in known:
            idx_pool = ev if sname == "ORACLE" else np.arange(len(Xu))
            for part, m in masks.items():
                sel = m[idx_pool]
                if sel.sum() < 20: continue           # too few rows to trust
                su = np.asarray(unk_s[sname])[sel] if sname != "ORACLE" else o_unk[sel]
                auc, tpr5 = metrics(np.asarray(known[sname]), su)
                rows.append(dict(cls=name, part=part, n=int(sel.sum()), scorer=sname,
                                 auroc=round(auc, 4), tpr_at_fpr5=round(tpr5, 4)))
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    df.to_csv(f"diag_auroc_seed{args.seed}{args.suffix}.csv", index=False)

if __name__ == "__main__":
    main()
