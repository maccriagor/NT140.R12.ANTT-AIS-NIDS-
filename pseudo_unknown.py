# pseudo_unknown.py -- Week 3 step 3: choose the scorer with a held-out KNOWN class.
# Never reads Hulk / Bot / slowloris. Retrains a (C-1)-class MLP under a new suffix.
import argparse, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
import skeleton as sk
import pipeline as pl
import scorers

def stratified_split(y, seed):
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return tr, va, te

def train_mlp(name, C, X, y, seed, epochs=10, bs=256, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    m = sk.build_model(name, C); opt = torch.optim.Adam(m.parameters(), lr)
    g = torch.Generator().manual_seed(seed); yt = torch.from_numpy(y)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(X), generator=g).numpy(); tot = 0.0
        for i in range(0, len(X), bs):
            b = perm[i:i+bs]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m(sk.to_input(torch.from_numpy(X[b]))), yt[b])
            loss.backward(); opt.step(); tot += loss.item() * len(b)
        print(f"  epoch {ep+1}/{epochs} loss {tot/len(X):.4f}")
    return m.eval()

def metrics(s_known, s_unk):
    y = np.r_[np.zeros(len(s_known)), np.ones(len(s_unk))]
    s = np.r_[s_known, s_unk]
    fpr, tpr, _ = roc_curve(y, s)
    return roc_auc_score(y, s), float(np.interp(0.05, fpr, tpr))

def stream_yield(flags, is_att, collect_rule="run4", min_len=4, window=30, min_flags=6, cap=320):
    is_att = np.asarray(is_att, dtype=bool)
    extra = dict(windows_triggered=0, trigger_episodes=0, spurious_windows=0)
    if collect_rule == "window":
        collected, col = pl.collect_from_flags(flags, window=window, min_flags=min_flags)
        rep = pl.window_collection_report(collected, col, is_att, cap=cap)
        extra = dict(windows_triggered=rep.windows_triggered, trigger_episodes=rep.trigger_episodes,
                     spurious_windows=rep.spurious_windows)
    else:
        col = pl.StreamCollector(min_len)            # same code path as the pipeline
        collected = []
        for i, f in enumerate(flags):
            r = col.push(i, bool(f))
            if r is not None:
                collected.extend(r)
        r = col.flush()
        if r is not None:
            collected.extend(r)

    buf = collected[:cap]
    n_att = max(int(is_att.sum()), 1)
    return dict(
        raw_eligible=len(collected),
        buffer_size=len(buf),
        attack_share_raw=float(is_att[collected].sum()) / n_att if collected else 0.0,
        attack_share_buf=float(is_att[buf].sum()) / n_att if buf else 0.0,
        purity_buf=float(is_att[buf].mean()) if buf else 0.0,
        **extra,
    )

def test_stream_yield_run4_matches_collector():
    rng = np.random.default_rng(0)
    for _ in range(50):
        flags = rng.random(400) < rng.uniform(0.02, 0.7)
        is_att = np.ones(400, bool)
        got = stream_yield(flags, is_att, "run4", cap=10**6)["raw_eligible"]
        runs, _, _ = None, None, None
        col = pl.StreamCollector(4); n = 0
        for i, f in enumerate(flags):
            r = col.push(i, bool(f)); n += len(r) if r else 0
        r = col.flush(); n += len(r) if r else 0
        assert got == n
        
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", required=True, help="substring of the known label to hold out, e.g. xss")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--out", default=".")
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--dedup-known", dest="dedup_known", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="reuse the pseudo-run checkpoint if it exists")
    ap.add_argument("--collect-rule", choices=["run4", "window"], default="run4")
    ap.add_argument("--min-run", type=int, default=4)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--W", type=int, default=30)
    ap.add_argument("--cap", type=int, default=320)
    ap.add_argument("--maha", action="store_true",
                    help="also score the global Mahalanobis variants (maha_pooled, maha_class); writes a *_maha.csv file")
    args = ap.parse_args()
    key = args.hold.lower(); tag = f"_pseudo_{key}" + ("_kdedup" if args.dedup_known else "")

    # ---- data: same loading as pipeline.main(), real unknowns discarded ----
    X, labels = sk.load_sample()
    if args.dedup_known:
        X, labels, _ = pl.resolve_payload_conflicts_known_only(X, labels, sk.UNKNOWN_KEYS)
    (Xk, lk), _ = sk.split_known_unknown(X, labels)
    lk = np.asarray(lk)

    held = sorted({str(l) for l in lk if key in str(l).lower()})
    assert len(held) == 1, f"--hold '{key}' must match exactly one known label, got {held}"
    hmask = np.array([str(l) == held[0] for l in lk])
    Xp, Xk2, lk2 = Xk[hmask], Xk[~hmask], lk[~hmask]        # Xp keeps file order
    print(f"held out: {held[0]} ({len(Xp)} rows); remaining known rows: {len(Xk2)}")

    names = sorted(set(lk2)); lm = {n: i for i, n in enumerate(names)}   # in memory only
    y = np.array([lm[l] for l in lk2], dtype=np.int64); C = len(names)
    benign = lm["BENIGN"]
    tr, va, te = stratified_split(y, args.seed)
    np.savez(os.path.join(args.out, f"splits_seed{args.seed}{tag}.npz"), train=tr, val=va, test=te)

    # ---- model: retrained under a new name ----
    os.makedirs(os.path.join(args.out, "weights"), exist_ok=True)
    ck = os.path.join(args.out, "weights", f"{args.model}_seed{args.seed}{tag}.pt")
    if args.reuse and os.path.exists(ck):
        model = sk.build_model(args.model, C); model.load_state_dict(torch.load(ck, map_location="cpu")); model.eval()
    else:
        model = train_mlp(args.model, C, Xk2[tr], y[tr], args.seed); torch.save(model.state_dict(), ck)

    F_te, L_te = scorers._feats_logits(model, Xk2[te])
    acc = (L_te.argmax(1).numpy() == y[te]).mean()
    print(f"sanity: {C}-class closed-set test acc = {acc:.4f} on {len(te)} rows (expect ~0.99)")
    F_va, L_va = scorers._feats_logits(model, Xk2[va]); F_p, L_p = scorers._feats_logits(model, Xp)

    # ---- scores: higher = more unknown; thresholds from known VALIDATION only ----

    def logit_scores(L):
        return {"softmax": -torch.softmax(L, 1).max(1).values.numpy(),
                "maxlogit": -L.max(1).values.numpy(),
                "energy": -torch.logsumexp(L, 1).numpy()}
    S = {"known": logit_scores(L_te), "val": logit_scores(L_va), "unk": logit_scores(L_p)}
    thr = {k: float(np.quantile(S["val"][k], args.coverage)) for k in S["val"]}

    for kind in ("knn", "kmeans"):
        fs = scorers.FeatureScorer(kind, n_centroids=8, centroid_overrides={benign: 32},
                                   coverage=args.coverage).fit(model, Xk2[tr], y[tr], Xk2[va])
        zero = [names[c] for c in range(C) if fs.thr[c] <= 1e-6]
        if zero:
            print(f"{kind}: zero-threshold classes = {zero}")
        for part, X_ in (("known", Xk2[te]), ("unk", Xp)):
            s, pred = fs.score(model, X_)
            S[part][kind] = s / np.maximum(fs.thr[pred], 1e-4)   # ratio: 1.0 = per-class threshold
        thr[kind] = 1.0

    h = scorers.HybridScorer(target_fu=1 - args.coverage).fit(model, Xk2[tr], y[tr], Xk2[va])
    print(f"hybrid: alpha per component = {h.alpha:.4f}, softmax t = {h.t_soft:.4f}")
    for part, X_ in (("known", Xk2[te]), ("unk", Xp)):
        S[part]["hybrid"], r_soft, r_knn = h.ratio(model, X_)
        if part == "unk":
            print(f"hybrid on held-out: softmax fires {np.mean(r_soft > 1):.3f}, knn fires {np.mean(r_knn > 1):.3f}, "
                  f"both {np.mean((r_soft > 1) & (r_knn > 1)):.3f}")
    thr["hybrid"] = 1.0
    
    if args.maha:      # global Mahalanobis, two threshold rules; thresholds from known VALIDATION only, like every other scorer
        for name_, mode in (("maha_pooled", "pooled"), ("maha_class", "per_class")):
            fm = scorers.FeatureScorer("maha", thr_mode=mode, coverage=args.coverage).fit(model, Xk2[tr], y[tr], Xk2[va])
            for part, X_ in (("known", Xk2[te]), ("unk", Xp)):
                s, pred = fm.score(model, X_)
                S[part][name_] = s / np.maximum(fm.thr[pred], 1e-4)    # ratio: 1.0 = threshold
            thr[name_] = 1.0

    # ---- stream: 300 BENIGN, 60% of the held-out class in file order, 300 BENIGN ----
    rng = np.random.default_rng(args.seed)
    bidx = rng.permutation(np.where(y[te] == benign)[0]); b1, b2 = bidx[:300], bidx[300:600]
    n_att = int(0.6 * len(Xp)); is_att = np.r_[np.zeros(300, bool), np.ones(n_att, bool), np.zeros(300, bool)]

    rows = []
    for k in ["softmax", "maxlogit", "energy", "knn", "kmeans", "hybrid"] + (["maha_pooled", "maha_class"] if args.maha else []):
        auc, tpr5 = metrics(S["known"][k], S["unk"][k])
        flags_k = S["known"][k] > thr[k]; flags_u = S["unk"][k] > thr[k]
        stream = np.r_[S["known"][k][b1], S["unk"][k][:n_att], S["known"][k][b2]] > thr[k]
        y_ = stream_yield(stream, is_att, collect_rule=args.collect_rule, min_len=args.min_run,
                  window=args.W, min_flags=args.k, cap=args.cap)
        rows.append(dict(
    scorer=k, rule=args.collect_rule, k=args.k, W=args.W, cap=args.cap,
    closed_set_acc=round(float(acc), 4),
    auroc=round(auc, 4), tpr_at_fpr5=round(tpr5, 4),
    known_false_unknown=round(float(flags_k.mean()), 4),
    flag_rate_heldout=round(float(flags_u.mean()), 4),
    raw_eligible=y_["raw_eligible"], collected=y_["buffer_size"],
    attack_share_raw=round(y_["attack_share_raw"], 4),
    attack_share=round(y_["attack_share_buf"], 4),
    purity=round(y_["purity_buf"], 4),
    windows_triggered=y_["windows_triggered"], trigger_episodes=y_["trigger_episodes"],
    spurious_windows=y_["spurious_windows"],
))
    rule_tag = f"run{args.min_run}" if args.collect_rule == "run4" else f"win{args.k}of{args.W}"
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    df.to_csv(os.path.join(args.out, f"pseudo{tag}_{rule_tag}_cap{args.cap}_seed{args.seed}{'_maha' if args.maha else ''}.csv"), index=False)

if __name__ == "__main__":
    main()
