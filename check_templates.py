# check_templates.py -- data-only check (no training, no scoring, writes no file).
# Question: of the held-out part of each unknown class, how many rows repeat an EXACT payload that is already in the
# stream part (the first 60% of the class, where packets are collected) or in the known data?
# If the numbers sit near the constant routed rates (Bot 0.547, slowloris 0.158, Hulk 0.000), routing is limited by
# exact payload templates, not by what the model learned.
#
#   py check_templates.py --dedup-known --seed 42
#
# INPUT: nothing to pass. Run it from the project folder. It reads the same files as check_step1.py:
#   capped_sample.pkl (via skeleton.load_sample), splits_seed42_kdedup.npz and weights/mlp_seed42_kdedup.pt (via diagnostic.load_everything).
# Assumption: held-out = the rows after the first 60% of each unknown class, in file order (same as pseudo_unknown.py / real_unknown_eval.py).
import argparse, hashlib
import numpy as np

N_PAYLOAD = 1500


def digests(X):
    return [hashlib.blake2b(np.ascontiguousarray(r[:N_PAYLOAD]).tobytes(), digest_size=8).digest() for r in X]


def template_stats(X_class, known_digests, frac=0.6):
    """Fractions over the held-out rows; X_class is in file order."""
    d = digests(X_class)
    n_stream = int(frac * len(d))
    stream_set, held = set(d[:n_stream]), d[n_stream:]
    in_stream = np.array([h in stream_set for h in held])
    in_known = np.array([h in known_digests for h in held])
    return dict(n_total=len(d), n_stream=n_stream, n_held=len(held),
                unique_in_stream=len(stream_set),
                held_in_stream=float(in_stream.mean()) if len(held) else float("nan"),
                held_in_known=float(in_known.mean()) if len(held) else float("nan"),
                held_in_either=float((in_stream | in_known).mean()) if len(held) else float("nan"))


def main():
    import diagnostic as dg
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--model", default="mlp")
    ap.add_argument("--out", default="."); ap.add_argument("--suffix", default="")
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--dedup-known", dest="dedup_known", action="store_true")
    ap.add_argument("--frac", type=float, default=0.6)
    args = ap.parse_args()

    _, _, X_tr, _, X_va, X_te, _, unk = dg.load_everything(args)
    known = set(digests(np.concatenate([X_tr, X_va, X_te])))
    print(f"\nknown rows hashed: {len(known)} distinct payloads\n")
    print(f"{'class':16s} {'rows':>6s} {'stream':>7s} {'held':>6s} {'uniq(stream)':>12s} "
          f"{'held in stream':>15s} {'held in known':>14s} {'either':>7s}")
    for name, X in unk.items():
        s = template_stats(X, known, args.frac)
        print(f"{name:16s} {s['n_total']:6d} {s['n_stream']:7d} {s['n_held']:6d} {s['unique_in_stream']:12d} "
              f"{s['held_in_stream']:15.3f} {s['held_in_known']:14.3f} {s['held_in_either']:7.3f}")
    print("\nrouted rates seen so far: Bot 0.547, slowloris 0.158, Hulk 0.000 (payload-only, 3 seeds)")


if __name__ == "__main__":
    main()
