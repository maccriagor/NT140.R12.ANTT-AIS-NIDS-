# check_flags_by_template.py -- read-only check (no training, writes no file).
# Splits the held-out part of each unknown class by payload type and reports how often the hybrid scorer flags each type:
#   "repeat"  = exact payload already present in the first 60% of the class (the stream part)
#   "new"     = exact payload not in the stream part
#   "shared"  = exact payload also present in the known data
#   "distinct"= not present in the known data
# It tests the mechanism suggested by check_templates.py: only some payload types are ever flagged, so only those are
# collected, learned and routed.
#
#   py check_flags_by_template.py --dedup-known --seed 42
#
# INPUT: nothing to pass; run it from the project folder, same files as check_templates.py / check_step1.py
# (capped_sample.pkl, splits_seed42_kdedup.npz, weights/mlp_seed42_kdedup.pt). It uses the row-split checkpoint that
# diagnostic.load_everything loads, i.e. the one behind Week 3 and check_step1.py, not the group-split models.
import argparse
import numpy as np
from check_templates import digests


def held_masks(X_class, known_digests, frac=0.6):
    """Boolean masks over the held-out rows (those after the first `frac` of the class, file order)."""
    d = digests(X_class)
    n_stream = int(frac * len(d))
    stream_set = set(d[:n_stream])
    held = d[n_stream:]
    repeat = np.array([h in stream_set for h in held], dtype=bool)
    shared = np.array([h in known_digests for h in held], dtype=bool)
    return n_stream, {"repeat": repeat, "new": ~repeat, "shared": shared, "distinct": ~shared}


def main():
    import diagnostic as dg, scorers
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--model", default="mlp")
    ap.add_argument("--out", default="."); ap.add_argument("--suffix", default="")
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--dedup-known", dest="dedup_known", action="store_true")
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--frac", type=float, default=0.6)
    args = ap.parse_args()

    model, C, X_tr, y_tr, X_va, X_te, y_te, unk = dg.load_everything(args)
    known = set(digests(np.concatenate([X_tr, X_va, X_te])))
    h = scorers.HybridScorer(target_fu=1 - args.coverage).fit(model, X_tr, y_tr, X_va)
    print(f"hybrid alpha={h.alpha:.4f} softmax t={h.t_soft:.4f}\n")
    print(f"{'class':16s} {'held rows':>10s} {'overall':>8s} | " + " | ".join(f"{k:>16s}" for k in ("repeat", "new", "shared", "distinct")))
    for name, X in unk.items():
        n_stream, masks = held_masks(X, known, args.frac)
        Xh = X[n_stream:]
        flags = h.ratio(model, Xh)[0] > 1.0
        cells = []
        for k in ("repeat", "new", "shared", "distinct"):
            m = masks[k]
            cells.append(f"n={int(m.sum()):5d} fl={flags[m].mean():.3f}" if m.any() else f"{'n=0':>16s}")
        print(f"{name:16s} {len(Xh):10d} {flags.mean():8.3f} | " + " | ".join(f"{c:>16s}" for c in cells))
    print("\nrouted rates seen so far: Bot 0.547, slowloris 0.158, Hulk 0.000")


if __name__ == "__main__":
    main()
