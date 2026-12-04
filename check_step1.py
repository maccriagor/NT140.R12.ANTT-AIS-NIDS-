# check_step1.py -- acceptance check for Week 6 step 1 (read-only: writes no file).
#   python check_step1.py --dedup-known --seed 42
# Same arguments as real_unknown_eval.py, so diagnostic.load_everything(args) sees what it expects.
import argparse
import numpy as np
import diagnostic as dg
import pipeline as pl
import scorers

# real_unknown_seed42_kdedup.csv, hybrid rows (rule "ratio > 1"); known_fu is measured on the known test split
BASELINE = {"known test": 0.0468, "Bot": 0.5674, "DoS Hulk": 0.0532, "DoS slowloris": 0.1792}
TOL = 0.002          # 0.2 percentage points


def old_detect_unknown(model, x, t, temperature=1.0):
    """Verbatim copy of detect_unknown before step 1."""
    conf, pred = pl.predict_conf(model, x, temperature=temperature)
    return conf, pred, conf < t


def same(a, b):
    return all(np.array_equal(u, v) for u, v in zip(a, b))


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
    sets = {"known test": X_te, **unk}
    t = pl.calibrate_threshold(model, X_va, args.coverage)

    # ---- A. default path must equal the pre-step-1 function exactly ----
    print("A. default path vs the pre-step-1 body (conf, pred, flags all identical)")
    pl.set_active_scorer("softmax")
    ok_a = True
    for name, X in sets.items():
        old = old_detect_unknown(model, X, t)
        ok = same(old, pl.detect_unknown(model, X, t)) and \
             same(old, pl.detect_unknown(model, X, t, scorer_type="softmax"))
        ok_a &= ok
        print(f"   {name:15s} {'identical' if ok else 'DIFFERENT'}")

    # ---- B. hybrid through pipeline.detect_unknown vs the Week 3 CSV ----
    h = scorers.HybridScorer(target_fu=1 - args.coverage).fit(model, X_tr, y_tr, X_va)
    print(f"\nB. hybrid through pipeline.detect_unknown   alpha={h.alpha:.4f}   softmax t={h.t_soft:.4f}")
    print(f"   {'set':15s} {'rows':>6s} {'flagged':>8s} {'rate':>7s} {'CSV':>7s} {'delta':>8s} "
          f"{'OR-vs-ratio rows':>17s}  result")
    pl.set_active_scorer("hybrid", h)
    ok_b = True
    for name, X in sets.items():
        _, _, fl = pl.detect_unknown(model, X, None)                           # active scorer
        _, _, fl2 = pl.detect_unknown(model, X, None, scorer_type="hybrid")    # explicit
        fl_ratio = h.ratio(model, X)[0] > 1.0                                  # rule used by real_unknown_eval.py
        rate = float(fl.mean())
        n_diff = int((fl != fl_ratio).sum())
        ref = BASELINE.get(name)
        if ref is None:
            res, delta = "n/a", float("nan")
        else:
            delta = rate - ref
            res = "PASS" if abs(delta) <= TOL else "FAIL"
            ok_b &= (res == "PASS")
        ok_b &= bool(np.array_equal(fl, fl2))
        ref_s = "-" if ref is None else f"{ref:.4f}"
        print(f"   {name:15s} {len(X):6d} {int(fl.sum()):8d} {rate:7.4f} {ref_s:>7s} {delta:+8.4f} "
              f"{n_diff:17d}  {res}")
    pl.set_active_scorer("softmax")                                            # leave module state clean

    print(f"\nSTEP 1: {'PASS' if ok_a and ok_b else 'FAIL'}  (A default identical: {ok_a}; B hybrid within {TOL}: {ok_b})")


if __name__ == "__main__":
    main()
