"""util.py CASES_JSON OLD_LOGS NEW_LOGS [CLOCKLESS]: warm-median cycles and share of Gemmini's 256 multiplies per cycle, old beside new.

OLD_LOGS and NEW_LOGS are comma-separated. A kernel with no multiplies is skipped."""
import json, re, statistics as st, sys
def load(paths):
    r = {}
    for p in paths.split(","):
        for l in open(p, errors="replace"):
            if m := re.match(r"CASE (\S+) (\d+) (\d+) (\d+)", l): r.setdefault(m[1], []).append(int(m[3]))
    return {k: st.median(v[1:] or v) for k, v in r.items()}
macs = {c["name"]: c["macs"] for f in sys.argv[1].split(",") for c in json.load(open(f))}
old, new = load(sys.argv[2]), load(sys.argv[3])
print("| kernel | old cycles | new cycles | gain | old util | new util |\n|---|---|---|---|---|---|")
for k in new:
    if k not in old or not macs.get(k): continue
    print(f"| {k} | {old[k]:,.0f} | {new[k]:,.0f} | {old[k]/new[k]:.1f}x | {macs[k]/old[k]/2.56:.1f}% | {macs[k]/new[k]/2.56:.1f}% |")
