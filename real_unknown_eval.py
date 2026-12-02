# real_unknown_eval.py -- Week 3: ONE evaluation on the real unknown classes.
# Scorers/thresholds fixed beforehand; known-VALIDATION calibration only. Do not edit after seeing output.
import argparse, json, os
import numpy as np, pandas as pd, torch
import diagnostic as dg, scorers, skeleton as sk
from pseudo_unknown import metrics, stream_yield

def all_scores(model, X, fs, h):
    F, L = scorers._feats_logits(model, X)
    c = torch.softmax(L, 1).max(1).values.numpy()
    s, pred = fs.score(model, X)
    return {"softmax": -c,
            "knn": s / np.maximum(fs.thr[pred], 1e-4),     # 1.0 = per-class threshold
            "hybrid": h.ratio(model, X)[0]}                 # > 1.0 = OR rule fires

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--model", default="mlp")
    ap.add_argument("--out", default="."); ap.add_argument("--suffix", default="")
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--dedup-known", dest="dedup_known", action="store_true")
    ap.add_argument("--W", type=int, default=30)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--cap", type=int, default=320)
    ap.add_argument("--collect-rule", choices=["run4", "window"], default="run4")
    ap.add_argument("--min-run", type=int, default=4)
    args = ap.parse_args()

    model, C, X_tr, y_tr, X_va, X_te, y_te, unk = dg.load_everything(args)
    benign = json.load(open(os.path.join(args.out, sk.LABEL_MAP_PATH)))["BENIGN"]
    X_known_all = np.concatenate([X_tr, X_va, X_te])

    fs = scorers.FeatureScorer("knn", coverage=args.coverage).fit(model, X_tr, y_tr, X_va)
    h = scorers.HybridScorer(target_fu=1 - args.coverage).fit(model, X_tr, y_tr, X_va)
    S_va = all_scores(model, X_va, fs, h); S_te = all_scores(model, X_te, fs, h)
    thr = {"softmax": float(np.quantile(S_va["softmax"], args.coverage)), "knn": 1.0, "hybrid": 1.0}
    print(f"hybrid alpha={h.alpha:.4f} softmax t={h.t_soft:.4f}")
    for k in thr:
        print(f"known test false-unknown [{k}] = {(S_te[k] > thr[k]).mean():.4f}")
    
    rng = np.random.default_rng(args.seed)
    bidx = rng.permutation(np.where(y_te == benign)[0]); b1, b2 = bidx[:300], bidx[300:600]
    rows = []
    for name, Xu in unk.items():                       # episode order, file order kept
        S_u = all_scores(model, Xu, fs, h)
        sh = dg.shared_mask(Xu, X_known_all)
        n_att = int(0.6 * len(Xu))
        is_att = np.r_[np.zeros(300, bool), np.ones(n_att, bool), np.zeros(300, bool)]
        for k in ("softmax", "knn", "hybrid"):
            stream = np.r_[S_te[k][b1], S_u[k][:n_att], S_te[k][b2]] > thr[k]
            y_ = stream_yield(stream, is_att, collect_rule=args.collect_rule, min_len=args.min_run,
                                          window=args.W, min_flags=args.k, cap=args.cap)
            n_kept, share, purity = y_["raw_eligible"], y_["attack_share_raw"], y_["purity_buf"]
            for part, m in (("all", np.ones(len(Xu), bool)), ("shared", sh), ("distinct", ~sh)):
                if m.sum() < 20: continue
                auc, tpr5 = metrics(S_te[k], S_u[k][m])
                
                rows.append(dict(cls=name, part=part, n=int(m.sum()), scorer=k,
                                 rule=args.collect_rule, k=args.k, W=args.W, cap=args.cap,
                                 auroc=round(auc, 4), tpr_at_fpr5=round(tpr5, 4),
                                 flag_rate=round(float((S_u[k][m] > thr[k]).mean()), 4),
                                 known_fu=round(float((S_te[k] > thr[k]).mean()), 4),
                                 collected=y_["raw_eligible"] if part == "all" else "",
                                 buffer_size=y_["buffer_size"] if part == "all" else "",
                                 attack_share=round(y_["attack_share_raw"], 4) if part == "all" else "",
                                 attack_share_buf=round(y_["attack_share_buf"], 4) if part == "all" else "",
                                 purity=round(y_["purity_buf"], 4) if part == "all" else "",
                                 windows_triggered=y_["windows_triggered"] if part == "all" else "",
                                 trigger_episodes=y_["trigger_episodes"] if part == "all" else "",
                                 spurious_windows=y_["spurious_windows"] if part == "all" else ""))
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    rule_tag = f"run{args.min_run}" if args.collect_rule == "run4" else f"win{args.k}of{args.W}"
    base = args.suffix or ("_kdedup" if args.dedup_known else "")
    df.to_csv(f"real_unknown_seed{args.seed}{base}_{rule_tag}_cap{args.cap}.csv", index=False)

if __name__ == "__main__":
    main()