# compare_dumps.py -- one table from several --dump JSON files (read-only).
#   py compare_dumps.py dump_grp_payload_s42.json dump_all_tasks.json ...
# or  py compare_dumps.py "dump_grp_*.json"       (quotes: the script expands the pattern itself)
import glob, json, sys

def cell(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"

def main():
    paths = []
    for a in sys.argv[1:]:
        paths += sorted(glob.glob(a)) or [a]
    if not paths:
        sys.exit("usage: py compare_dumps.py DUMP.json [DUMP2.json ...]")
    head = ["file", "seed", "split", "extra_feats", "class", "collected", "accepted",
            "new_acc", "flag_before", "flag_after", "routed", "attack_share_raw"]
    rows = []
    for p in paths:
        d = json.load(open(p, encoding="utf-8"))
        a = d.get("args", {})
        cfg = (p.split("\\")[-1].split("/")[-1], a.get("seed"), a.get("split_mode", "row"), a.get("extra_feats") or "-")
        for e in d.get("episodes", []):
            g = e.get("gate") or {}
            col = e.get("collection") or {}
            rows.append(list(cfg) + [e.get("true_attack"), e.get("n_collected"),
                                     "skipped" if e.get("gate") is None else ("yes" if e.get("accepted") else "NO"),
                                     cell(g.get("new_class_acc")), cell(e.get("heldout_before_unknown_rate")),
                                     cell(e.get("heldout_after_unknown_rate")), cell(e.get("heldout_routed_rate")),
                                     cell(col.get("attack_share_raw"))])
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(head)] if rows else [len(h) for h in head]
    line = lambda r: "  ".join(c.ljust(w[i]) for i, c in enumerate(r))
    print(line(head)); print(line(["-" * x for x in w]))
    for r in rows:
        print(line(r))
    print("\nsoftmax flag rate at coverage 0.95 (week3_report) and hybrid fingerprint:")
    for p in paths:
        d = json.load(open(p, encoding="utf-8")); r = d.get("week3_report", {})
        print(f"  {p}: Hulk {cell(r.get('flag_rate[DoS Hulk]'))}  Bot {cell(r.get('flag_rate[Bot]'))}  "
              f"slowloris {cell(r.get('flag_rate[DoS slowloris]'))}  known false-unknown {cell(r.get('false_unknown_all'))}")

if __name__ == "__main__":
    main()
