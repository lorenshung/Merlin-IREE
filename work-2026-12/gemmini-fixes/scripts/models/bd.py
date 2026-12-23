"""bd.py LOG [LOG2]: per-dispatch cycles from PERFX rows (seq,begin,end,ordinal,x,y,z,name), side by side, largest first."""
import collections, re, sys
def load(p):
    d = collections.OrderedDict()
    for l in open(p, errors="replace"):
        m = re.search(r"PERFX,(\d+),(\d+),(\d+),\d+,(\d+),(\d+),(\d+),\S*?(dispatch_\d+_\S+)", l)
        if m: d[int(m[1])] = (int(m[3]) - int(m[2]), m[7], int(m[4]) * int(m[5]) * int(m[6]))
    return d
L = [load(p) for p in sys.argv[1:]]
print("total", *(f"{sum(v[0] for v in d.values()):,}" for d in L), "rows", *(len(d) for d in L))
g = collections.defaultdict(lambda: [0] * (len(L) + 1))
for k, d in enumerate(L):
    for c, n, _ in d.values(): g[re.sub(r"dispatch_\d+_", "", n)][k] += c; g[re.sub(r"dispatch_\d+_", "", n)][-1] += k == 0
for n, v in sorted(g.items(), key=lambda x: -x[1][len(L) - 1])[:26]: print(f"{n[:58]:58s} n={v[-1]:<3d}" + "".join(f"{c:>15,}" for c in v[:-1]))
