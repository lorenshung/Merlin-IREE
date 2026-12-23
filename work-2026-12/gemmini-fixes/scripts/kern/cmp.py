"""cmp.py LOG [LOG...]: warm-median cycles per case, one column per uartlog."""
import re, statistics as st, sys
cols, names = [], []
for p in sys.argv[1:]:
    d, c = {}, {}
    for l in open(p, errors="replace"):
        m = re.search(r"CASE (\S+) (\d+) (\d+) (\d+)", l)
        if m: d.setdefault(m[1], {})[int(m[2])] = int(m[3])
        m = re.search(r"CHECK (\S+) (-?\d+)", l)
        if m: c[m[1]] = m[2]
    r = {k: (st.median([v for i, v in x.items() if i] or [x[0]]), c.get(k, "?")) for k, x in d.items()}
    cols.append(r); names += [n for n in r if n not in names]
for n in names:
    v = [c.get(n) for c in cols]
    print(f"{n:24s}" + "".join(f"{int(x[0]):>14,d}{'' if x[1]=='0' else '!'+x[1]}" if x else f"{'-':>14s}" for x in v) + (f"  {v[0][0]/v[-1][0]:6.2f}x" if len(v) > 1 and v[0] and v[-1] else ""))
