# check_step2.py -- acceptance check for Week 6 step 2, part 1 (read-only: writes no file).
#   python check_step2.py --dedup-known --seed 42
# Fits the hybrid scorer from the data now kept in MemoryModule (capped bank + full validation) and compares it
# with the step 1 result, which was fitted on the raw train / validation split.
import argparse
import numpy as np
import diagnostic as dg
import pipeline as pl
import scorers

# step 1 output (check_step1.py, seed 42, --dedup-known): flagged rows per set, alpha, softmax t
EXPECT_FLAGGED = {"known test": 589, "DoS Hulk": 532, "Bot": 1443, "DoS slowloris": 1792}
EXPECT_ALPHA, EXPECT_T = 0.0292, 0.9499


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
    y_va_dummy = np.zeros(len(X_va), dtype=np.int64)       # only X_va is used to calibrate; labels are not needed here
    memory = pl.MemoryModule.build((X_tr, y_tr), (X_va, y_va_dummy), seed=args.seed)
    print("memory:", memory.summary())
    print("bank rows per class:", np.bincount(memory.bank_y).tolist())

    h = scorers.HybridScorer(target_fu=1 - args.coverage).fit(model, memory.bank_X, memory.bank_y, memory.cal_X)
    ok = round(h.alpha, 4) == EXPECT_ALPHA and round(h.t_soft, 4) == EXPECT_T
    print(f"\nhybrid fitted from memory: alpha={h.alpha:.4f} (expect {EXPECT_ALPHA})  "
          f"softmax t={h.t_soft:.4f} (expect {EXPECT_T})  {'PASS' if ok else 'FAIL'}")

    pl.set_active_scorer("hybrid", h)
    print(f"\n   {'set':15s} {'rows':>6s} {'flagged':>8s} {'expect':>7s}  result")
    for name, X in {"known test": X_te, **unk}.items():
        n = int(pl.detect_unknown(model, X, None)[2].sum())
        exp = EXPECT_FLAGGED.get(name)
        res = "n/a" if exp is None else ("PASS" if n == exp else "FAIL")
        ok &= res != "FAIL"
        print(f"   {name:15s} {len(X):6d} {n:8d} {str(exp):>7s}  {res}")
    pl.set_active_scorer("softmax")
    print(f"\nSTEP 2 (part 1, memory-based scorer == raw-data scorer): {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
