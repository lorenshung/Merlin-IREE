"""canon.py LOG: warm-median F2 cycles of the 16 canonical kernels beside October's (kernels-A-int8.csv and the fp32 rows)."""
import csv, re, statistics, sys
r, ck = {}, {}
for l in open(sys.argv[1], errors="replace"):
    if m := re.match(r"CASE (\S+) (\d+) (\d+) (\d+)", l): r.setdefault(m[1], []).append(int(m[3]))
    if m := re.match(r"CHECK (\S+) (\d)", l): ck[m[1]] = "ok" if m[2] == "0" else "WRONG"
old = {x["kernel"]: x for x in csv.DictReader(open("/scratch2/loren/aws/f2-cycles/kernels-all-cases.csv"))}
print("| kernel | October | now | gain | MAC/cycle | spread | check |\n|---|---|---|---|---|---|---|")
for c, o in old.items():
    if len(r.get(c, [])) < 2: continue
    w = r[c][1:]; n = statistics.median(w); p = float(o["warm_median"])
    print(f"| {c} {o["dtype"]} | {p:,.0f} | {n:,.0f} | {p/n:.2f}x | {float(o['MACs'])/n:.1f} | {100*(max(w)-min(w))/n:.1f}% | {ck.get(c)} |")
