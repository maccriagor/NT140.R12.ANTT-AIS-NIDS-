# pseudo_sweep.py -- Week 3 option 2: several held-out known classes x seeds, one combined CSV
import subprocess, sys, os
import pandas as pd

HOLDS = ["xss", "infiltration", "brute", "portscan", "ssh"]   # each must match exactly one known label
SEEDS = [42, 7, 123]
RULES = [
    ("run4", "run4", []),
    ("window", "win6of30", ["--k", "6", "--W", "30"]),
]
CAP = 320


frames = []
for rule, rule_tag, rule_args in RULES:
    for seed in SEEDS:
        for hold in HOLDS:
            csv = f"pseudo_pseudo_{hold}_kdedup_{rule_tag}_cap{CAP}_seed{seed}.csv"
            if not os.path.exists(csv):
                print(f"=== rule={rule_tag} hold={hold} seed={seed} ===", flush=True)
                r = subprocess.run([
                    sys.executable, "pseudo_unknown.py",
                    "--hold", hold, "--dedup-known",
                    "--seed", str(seed), "--reuse",
                    "--collect-rule", rule, "--cap", str(CAP),
                    *rule_args,
                ])
                if r.returncode != 0:
                    print(f"FAILED: rule={rule_tag} hold={hold} seed={seed} (continuing)")
                    continue
            df = pd.read_csv(csv)
            df.insert(0, "hold", hold)
            df.insert(1, "seed", seed)
            frames.append(df)

all_ = pd.concat(frames, ignore_index=True)
all_.to_csv("pseudo_sweep_all.csv", index=False)

# per held-out class: mean over seeds
cols = ["tpr_at_fpr5", "known_false_unknown", "flag_rate_heldout",
        "raw_eligible", "attack_share_raw", "attack_share", "purity", "spurious_windows"]
print(all_.groupby(["rule", "hold", "scorer"])[cols].mean().round(3).to_string())

# paired comparison: same (hold, seed, scorer), window minus run4
p = all_.pivot_table(index=["hold", "seed", "scorer"], columns="rule",
                     values=["attack_share_raw", "purity"])
d_share = p["attack_share_raw"]["window"] - p["attack_share_raw"]["run4"]
d_pur = p["purity"]["window"] - p["purity"]["run4"]
summ = pd.DataFrame({"d_share_mean": d_share.groupby("scorer").mean(),
                     "window_better": (d_share > 0).groupby("scorer").sum(),
                     "d_purity_mean": d_pur.groupby("scorer").mean(),
                     "purity_drop_gt_0.05": (d_pur < -0.05).groupby("scorer").sum(),
                     "n": d_share.groupby("scorer").size()})
print("\nwindow minus run4:\n", summ.round(3).to_string())

# scorer selection, per rule, on RAW yield (the capped share saturates at the cap)
single = all_[all_.scorer != "hybrid"]
best = single.loc[single.groupby(["rule", "hold", "seed"])["attack_share_raw"].idxmax()]
print("\nbest single scorer per (rule, hold, seed):\n", best.groupby(["rule", "scorer"]).size().to_string())
hy = all_[all_.scorer == "hybrid"].set_index(["rule", "hold", "seed"])["attack_share_raw"]
gap = (best.set_index(["rule", "hold", "seed"])["attack_share_raw"] - hy).rename("best_single_minus_hybrid")
print("\nhybrid gap to best single (raw share):\n", gap.round(3).to_string())
print("\nhybrid known_false_unknown > 0.05:",
      int((all_[all_.scorer == "hybrid"].known_false_unknown > 0.05).sum()), "of", len(all_[all_.scorer == "hybrid"]), "runs")
