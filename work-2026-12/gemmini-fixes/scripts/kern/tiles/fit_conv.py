"""fit_conv.py: compare loopConvCycles with conv_points.txt, warm U250 cycles of 48 tiles of 4 native convolutions.

Each point is <kernel>__<output rows>_<output columns>_<output channels>_<input channels>, cycles, 0 if the output was exact.
The points include Rocket's padding, which is the same for every tile of a kernel. With --fit, search the constants."""
import collections, itertools, os, sys
up = lambda a, b: -(-a // b)
Shape = collections.namedtuple('Shape', 'out filters stride depth')
Fit = collections.namedtuple('Fit', 'mean_error worst_pick')
shapes = {'nconv_56_64_relu_B': Shape(56, 64, 1, 64), 'nconv_28_128_nobias_B': Shape(28, 128, 1, 128),
          'nconv_14_256_relu_B': Shape(14, 256, 1, 256), 'nconv_56_128_s2_relu_B': Shape(28, 128, 2, 128)}
points = collections.defaultdict(dict)
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'conv_points.txt')):
    n, c, bad = l.split(); assert bad == '0'; k, t = n.split('__'); points[k][tuple(map(int, t.split('_')))] = int(c)
def cycles(shape, tile, load, store, start, new_row, min_rows):
    N, F, s, C = shape; r, q, o, i = tile; total = compute = stores = 0
    for a, b, f, c in itertools.product(range(0, N, r), range(0, N, q), range(0, F, o), range(0, C, i)):
        R, Q, O, I = min(r, N - a), min(q, N - b), min(o, F - f), min(i, C - c); pixels = (R * s + 2) * (Q * s + 2)
        loads = load * (pixels * up(I, 64) + 9 * I * up(O, 64)) + new_row * ((pixels if I < C else 0) + (9 * I if O < F else 0))
        total += max(compute, loads, stores)
        compute = start + R * sum(max(min_rows, min(16, Q - x)) for x in range(0, Q, 16)) * 9 * up(O, 16) * up(I, 16)
        stores = store * R * Q * up(O, 64) if c + I == C else 0
    return total + compute + stores
def score(p):
    err, worst = [], 1
    for k, d in points.items():
        m = {t: cycles(shapes[k], t, *p) for t in d}; gap = sorted(d[t] - m[t] for t in d)[len(d) // 2]
        err += [abs(d[t] - m[t] - gap) / d[t] for t in d]; worst = max(worst, d[min(m, key=m.get)] / min(d.values()))
    return Fit(sum(err) / len(err), worst)
print('compiler constants', score((7, 10, 250, 2, 8)))
if '--fit' in sys.argv:
    grid = itertools.product((6, 7, 8), (10,), (0, 250, 500), (0, 2), (1, 4, 6, 8, 10, 12, 16))
    for s, p in sorted((score(p), p) for p in grid)[:5]: print(p, s)
