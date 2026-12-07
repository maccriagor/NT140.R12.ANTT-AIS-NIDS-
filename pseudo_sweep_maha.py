# pseudo_sweep_maha.py -- Week 6 step 3: the global Mahalanobis scorer on held-out KNOWN classes only.
# Never reads Hulk / Bot / slowloris. Same 5 held-out classes x 3 seeds x 2 collection rules as pseudo_sweep.py.
#
# DECISION RULE, fixed BEFORE any result was seen (do not edit after running):
#   A variant (maha_pooled, maha_class) qualifies for ONE look at the real unknowns only if, under BOTH rules, in the
#   15 paired (hold, seed) runs against the hybrid scorer:
#     (1) mean(attack_share_raw - hybrid's) > 0
#     (2) it is strictly better in at least 8 of the 15 runs
#     (3) its mean known_false_unknown <= 0.06
#     (4) mean(purity - hybrid's) >= -0.05, over the runs where both collected something
#   If both variants qualify, the one with the larger mean gain (averaged over both rules) goes forward; the other is dropped.
#   If none qualifies, the scorer stays an optional extra and the real unknowns are not looked at.
#   The thresholds above are fixed in advance and were not tuned on any result.
import subprocess, sys, os
import numpy as np
import pandas as pd

HOLDS = ["xss", "infiltration", "brute", "portscan", "ssh"]
SEEDS = [42, 7, 123]
RULES = [("run4", "run4", []), ("window", "win6of30", ["--k", "6", "--W", "30"])]
CAP = 320
CANDIDATES = ["maha_pooled", "maha_class"]

frames = []
for rule, rule_tag, rule_args in RULES:
    for seed in SEEDS:
        for hold in HOLDS:
            csv = f"pseudo_pseudo_{hold}_kdedup_{rule_tag}_cap{CAP}_seed{seed}_maha.csv"
            if not os.path.exists(csv):
                print(f"=== rule={rule_tag} hold={hold} seed={seed} ===", flush=True)
                r = subprocess.run([sys.executable, "pseudo_unknown.py", "--hold", hold, "--dedup-known",
                                    "--seed", str(seed), "--reuse", "--collect-rule", rule, "--cap", str(CAP),
                                    "--maha", *rule_args])
                if r.returncode != 0:
                    print(f"FAILED: rule={rule_tag} hold={hold} seed={seed} (continuing)")
                    continue
            df = pd.read_csv(csv)
            df.insert(0, "hold", hold); df.insert(1, "seed", seed)
            frames.append(df)

all_ = pd.concat(frames, ignore_index=True)
all_.to_csv("pseudo_sweep_maha_all.csv", index=False)

# ---- 1. reproduction check: the old scorers must give exactly the numbers of the earlier sweep ----
if os.path.exists("pseudo_sweep_all.csv"):
    old = pd.read_csv("pseudo_sweep_all.csv")
    keys = ["rule", "hold", "seed", "scorer"]
    m = all_.merge(old, on=keys, suffixes=("", "_old"))
    m = m[m.scorer.isin(["softmax", "knn", "hybrid"])]
    for col in ("attack_share_raw", "known_false_unknown", "flag_rate_heldout"):
        print(f"reproduction check {col}: max |new - old| = {(m[col] - m[col + '_old']).abs().max():.6f} over {len(m)} rows")
else:
    print("pseudo_sweep_all.csv not found: reproduction check skipped")

# ---- 2. means over seeds, new scorers next to the old ones ----
cols = ["auroc", "tpr_at_fpr5", "known_false_unknown", "flag_rate_heldout", "attack_share_raw", "purity"]
show = all_[all_.scorer.isin(["softmax", "knn", "hybrid"] + CANDIDATES)]
print("\nmean over seeds:\n", show.groupby(["rule", "hold", "scorer"])[cols].mean().round(3).to_string())

# ---- 3. the pre-registered decision ----
print("\npaired comparison against hybrid (15 runs per rule):")
gains, qualifies = {}, {}
for sc in CANDIDATES:
    ok, per_rule = True, []
    for rule in ("run4", "window"):
        a = all_[(all_.rule == rule) & (all_.scorer == sc)].set_index(["hold", "seed"])
        h = all_[(all_.rule == rule) & (all_.scorer == "hybrid")].set_index(["hold", "seed"])
        d = (a.attack_share_raw - h.attack_share_raw).dropna()
        both = (a.collected > 0) & (h.collected > 0)
        dp = (a.purity - h.purity)[both].dropna()
        c1, c2 = d.mean() > 0, int((d > 0).sum()) >= 8
        c3, c4 = a.known_false_unknown.mean() <= 0.06, (dp.mean() >= -0.05) if len(dp) else False
        per_rule.append(d.mean())
        ok &= bool(c1 and c2 and c3 and c4)
        print(f"  {sc:12s} {rule:6s} n={len(d)} mean gain {d.mean():+.3f} | better in {int((d > 0).sum())}, worse in {int((d < 0).sum())} | "
              f"known_fu {a.known_false_unknown.mean():.3f} | purity diff {dp.mean() if len(dp) else float('nan'):+.3f} (n={len(dp)}) "
              f"| conditions (1)(2)(3)(4) = {c1}/{c2}/{c3}/{c4}")
    gains[sc], qualifies[sc] = float(np.mean(per_rule)), ok
winners = [s for s in CANDIDATES if qualifies[s]]
if winners:
    best = max(winners, key=lambda s: gains[s])
    print(f"\nVERDICT: {best} qualifies for ONE look at the real unknowns (mean gain {gains[best]:+.3f}).")
else:
    print("\nVERDICT: no variant qualifies. Keep the Mahalanobis scorer as an optional extra; do not look at the real unknowns.")
