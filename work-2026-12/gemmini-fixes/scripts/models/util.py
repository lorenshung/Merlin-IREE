"""util.py LOG...: multiplies, cycles and utilization of a 16x16 Gemmini, from the per-dispatch rows of a trace run.

A dispatch name holds its loop sizes and element types, so the product of the sizes is its number of multiplies.
"""
import math, re, sys
PEAK = 256
def rows(path):
    for line in open(path, errors="replace"):
        if line.startswith("TRACE_BEGIN 1"): return  # A second run of the model.
        m = re.search(r"PERFX,\d+,(\d+),(\d+),\d+,(\d+),(\d+),(\d+),\S*?dispatch_\d+_(\S+)", line)
        if m: yield m[6], int(m[2]) - int(m[1])
def classify(name):
    m = re.match(r"(?:batch_)?(?:matmul|conv)(?:_like)?_([\dx]+)_(\S+)", name)
    if not m: return "other", 0
    macs = math.prod(map(int, m[1].split("x")))
    if m[2].startswith("i8xi8"): return "int8", macs
    return ("fp32", macs) if m[2].startswith("f32") and not name.startswith("conv_64x56") else ("other", 0)
for path in sys.argv[1:]:
    total = {k: [0, 0] for k in ("int8", "fp32", "other")}
    for name, cycles in rows(path):
        kind, macs = classify(name)
        total[kind][0] += macs; total[kind][1] += cycles
    run = [int(x) for x in re.findall(r"INVOKE 0 cycles=(\d+)", open(path, errors="replace").read())]
    whole = run[0] if run else sum(c for _, c in total.values())
    print(path, f"cycles {whole:,}")
    print(f"  int8 {total['int8'][0]/1e9:.3f}G multiplies, {total['int8'][1]:,} cycles in those steps ({total['int8'][1]/whole:.1%} of the run), utilization in step {total['int8'][0]/max(1,total['int8'][1])/PEAK:.2%}, over the run {total['int8'][0]/whole/PEAK:.2%}")
    print(f"  fp32 {total['fp32'][0]/1e9:.3f}G multiplies, {total['fp32'][1]/whole:.1%} of the run; other steps {total['other'][1]/whole:.1%}")
