"""Write one int8 linalg program per ATen overload that Merlin places on Gemmini.

Each program is the plain form an int8 frontend would give IREE. Contractions use i8 x i8 -> i32.
usage: gen57.py OUTDIR
"""
import json, sys
out = sys.argv[1]
P = {}

def T(shape, t): return "tensor<" + "x".join(map(str, shape)) + ("x" if shape else "") + t + ">"
def amap(n, exprs): return "affine_map<(%s) -> (%s)>" % (", ".join(f"d{i}" for i in range(n)), ", ".join(exprs))
def ident(n): return amap(n, [f"d{i}" for i in range(n)])
def fn(args, ret, body): return "func.func @forward(%s) -> (%s) {\n%s\n}\n" % (", ".join(f"%{n}: {t}" for n, t in args), ", ".join(ret), body)

def eltwise(ins, shape, body, ot="i32"):
    """Elementwise op on i8 inputs widened to i32. `body` defines %r from %x0, %x1."""
    n = len(shape); k = len(ins); it = T(shape, "i8"); o = T(shape, ot)
    ext = "\n".join(f"    %x{i} = arith.extsi %b{i} : i8 to i32" for i in range(k))
    return fn([(a, it) for a in ins], [o], f"""  %e = tensor.empty() : {o}
  %g = linalg.generic {{indexing_maps = [{", ".join([ident(n)] * (k + 1))}], iterator_types = [{", ".join(['"parallel"'] * n)}]}}
    ins({", ".join("%" + a for a in ins)} : {", ".join([it] * k)}) outs(%e : {o}) {{
  ^bb0({", ".join(f"%b{i}: i8" for i in range(k))}, %z: {ot}):
{ext}
{body}
    linalg.yield %r : {ot}
  }} -> {o}
  return %g : {o}""")

S = (16, 16)
CLAMP = "    %lo = arith.constant -128 : i32\n    %hi = arith.constant 127 : i32\n    %m0 = arith.maxsi %s, %lo : i32\n    %m1 = arith.minsi %m0, %hi : i32\n    %r = arith.trunci %m1 : i32 to i8"
c = lambda v: f"    %c = arith.constant {v} : i32\n"
P["add.Tensor"] = eltwise(["a", "b"], S, "    %s = arith.addi %x0, %x1 : i32\n" + CLAMP, "i8")
P["sub.Tensor"] = eltwise(["a", "b"], S, "    %s = arith.subi %x0, %x1 : i32\n" + CLAMP, "i8")
P["add.Scalar"] = eltwise(["a"], S, c(3) + "    %r = arith.addi %x0, %c : i32")
P["sub.Scalar"] = eltwise(["a"], S, c(3) + "    %r = arith.subi %x0, %c : i32")
P["mul.Scalar"] = eltwise(["a"], S, c(2) + "    %r = arith.muli %x0, %c : i32")
P["neg.default"] = eltwise(["a"], S, c(0) + "    %r = arith.subi %c, %x0 : i32")
P["relu.default"] = eltwise(["a"], S, c(0) + "    %s = arith.maxsi %x0, %c : i32\n    %r = arith.trunci %s : i32 to i8", "i8")
P["div.Scalar"] = eltwise(["a"], S, "    %f = arith.sitofp %x0 : i32 to f32\n    %h = arith.constant 5.0e-01 : f32\n    %q = arith.mulf %f, %h : f32\n    %n = math.roundeven %q : f32\n    %r = arith.fptosi %n : f32 to i8", "i8")
for k in ("_to_copy.default", "alias.default", "clone.default", "copy.default", "squeeze.dim", "squeeze.dims", "unsqueeze.default"):
    P[k] = eltwise(["a"], S, c(0) + "    %r = arith.addi %x0, %c : i32")

def move(ishape, body, oshape, nin=1): return fn([(f"a{i}", T(ishape, "i8")) for i in range(nin)], [T(oshape, "i8")], body + f"\n  return %r : {T(oshape, 'i8')}")
A = T(S, "i8")
def gather(ishape, oshape, exprs):
    """Movement written as an index map from output to input, one linalg.generic."""
    n = len(oshape); i, o = T(ishape, "i8"), T(oshape, "i8")
    idx = "\n".join(f"    %d{k} = linalg.index {k} : index" for k in range(n))
    ap = "\n".join(f"    %i{j} = affine.apply {amap(n, [e])}({', '.join(f'%d{k}' for k in range(n))})" for j, e in enumerate(exprs))
    return move(ishape, f"""  %e = tensor.empty() : {o}
  %r = linalg.generic {{indexing_maps = [{ident(n)}], iterator_types = [{", ".join(['"parallel"'] * n)}]}} outs(%e : {o}) {{
  ^bb0(%z: i8):
{idx}
{ap}
    %v = tensor.extract %a0[{", ".join(f"%i{j}" for j in range(len(exprs)))}] : {i}
    linalg.yield %v : i8
  }} -> {o}""", oshape)
P["permute.default"] = move(S, f"  %e = tensor.empty() : {A}\n  %r = linalg.transpose ins(%a0 : {A}) outs(%e : {A}) permutation = [1, 0]", S)
P["flip.default"] = gather(S, S, ["15 - d0", "15 - d1"])
P["diagonal.default"] = gather(S, (16,), ["d0", "d0"])
P["as_strided.default"] = gather(S, (8, 16), ["2 * d0", "d1"])
P["upsample_nearest2d.vec"] = gather(S, (32, 32), ["d0 floordiv 2", "d1 floordiv 2"])
P["repeat.default"] = gather(S, (32, 16), ["d0 mod 16", "d1"])
P["reflection_pad1d.default"] = gather(S, (16, 17), ["d0", "15 - (d1 - 1) mod 16"]).replace("15 - (d1 - 1) mod 16", "(d1 + 15) mod 16")
def pad(shape, mode, dims):
    """Edge pads read a clamped or mirrored index, computed with max and min."""
    n = len(shape); osh = tuple(s + 2 * (k in dims) for k, s in enumerate(shape)); i, o = T(shape, "i8"), T(osh, "i8")
    b = []
    for k, s in enumerate(shape):
        b.append(f"    %d{k} = linalg.index {k} : index")
        if k not in dims: b.append(f"    %i{k} = arith.addi %d{k}, %c0 : index"); continue
        b.append(f"    %t{k} = arith.subi %d{k}, %c1 : index\n    %l{k} = arith.constant {s - 1} : index")
        if mode == "replicate": b.append(f"    %u{k} = arith.maxsi %t{k}, %c0 : index\n    %i{k} = arith.minsi %u{k}, %l{k} : index")
        else: b.append(f"    %u{k} = math.absi %t{k} : index\n    %w{k} = arith.subi %l{k}, %u{k} : index\n    %y{k} = math.absi %w{k} : index\n    %i{k} = arith.subi %l{k}, %y{k} : index")
    return move(shape, f"  %c0 = arith.constant 0 : index\n  %c1 = arith.constant 1 : index\n  %e = tensor.empty() : {o}\n  %r = linalg.generic {{indexing_maps = [{ident(n)}], iterator_types = [{', '.join(['\"parallel\"'] * n)}]}} outs(%e : {o}) {{\n  ^bb0(%z: i8):\n" + "\n".join(b) + f"\n    %v = tensor.extract %a0[{', '.join(f'%i{k}' for k in range(n))}] : {i}\n    linalg.yield %v : i8\n  }} -> {o}", osh)
P["reflection_pad1d.default"] = pad(S, "reflect", {1})
P["reflection_pad2d.default"] = pad((1, 16, 16), "reflect", {1, 2})
P["reflection_pad3d.default"] = pad((1, 4, 16, 16), "reflect", {1, 2, 3})
P["replication_pad2d.default"] = pad((1, 16, 16), "replicate", {1, 2})
P["replication_pad3d.default"] = pad((1, 4, 16, 16), "replicate", {1, 2, 3})
P["constant_pad_nd.default"] = move(S, f"  %c = arith.constant 0 : i8\n  %r = tensor.pad %a0 low[1, 1] high[1, 1] {{\n  ^bb0(%i: index, %j: index):\n    tensor.yield %c : i8\n  }} : {A} to {T((18, 18), 'i8')}", (18, 18))
P["cat.default"] = move(S, f"  %r = tensor.concat dim(0) %a0, %a1 : ({A}, {A}) -> {T((32, 16), 'i8')}", (32, 16), 2)
P["slice.Tensor"] = move(S, f"  %r = tensor.extract_slice %a0[1, 1] [8, 15] [2, 1] : {A} to {T((8, 15), 'i8')}", (8, 15))
P["select.int"] = move(S, f"  %r = tensor.extract_slice %a0[3, 0] [1, 16] [1, 1] : {A} to {T((16,), 'i8')}", (16,))
P["split_with_sizes.default"] = fn([("a0", A)], [T((4, 16), "i8"), T((12, 16), "i8")], f"  %r = tensor.extract_slice %a0[0, 0] [4, 16] [1, 1] : {A} to {T((4, 16), 'i8')}\n  %s = tensor.extract_slice %a0[4, 0] [12, 16] [1, 1] : {A} to {T((12, 16), 'i8')}\n  return %r, %s : {T((4, 16), 'i8')}, {T((12, 16), 'i8')}")
P["slice_scatter.default"] = fn([("a", A), ("b", T((8, 16), "i8"))], [A], f"  %r = tensor.insert_slice %b into %a[0, 0] [8, 16] [2, 1] : {T((8, 16), 'i8')} into {A}\n  return %r : {A}")
P["select_scatter.default"] = fn([("a", A), ("b", T((16,), "i8"))], [A], f"  %r = tensor.insert_slice %b into %a[3, 0] [1, 16] [1, 1] : {T((16,), 'i8')} into {A}\n  return %r : {A}")
P["expand.default"] = move((16,), f"  %e = tensor.empty() : {A}\n  %r = linalg.broadcast ins(%a0 : {T((16,), 'i8')}) outs(%e : {A}) dimensions = [0]", S)
P["view.default"] = move((16, 32), f"  %f = tensor.collapse_shape %a0 [[0, 1]] : {T((16, 32), 'i8')} into {T((512,), 'i8')}\n  %r = tensor.expand_shape %f [[0, 1]] output_shape [32, 16] : {T((512,), 'i8')} into {T((32, 16), 'i8')}", (32, 16))
for k, sh in (("full.default", S), ("full_like.default", S), ("fill.Scalar", S), ("scalar_tensor.default", (1,))):
    o = T(sh, "i8"); P[k] = fn([], [o], f"  %c = arith.constant 5 : i8\n  %e = tensor.empty() : {o}\n  %r = linalg.fill ins(%c : i8) outs(%e : {o}) -> {o}\n  return %r : {o}")

def reduce(ishape, oshape, nd, imap, omap, iters, div=None):
    i, o = T(ishape, "i8"), T(oshape, "i32"); r = f"""  %c0 = arith.constant 0 : i32
  %e = tensor.empty() : {o}
  %f = linalg.fill ins(%c0 : i32) outs(%e : {o}) -> {o}
  %s = linalg.generic {{indexing_maps = [{amap(nd, imap)}, {amap(nd, omap)}], iterator_types = [{", ".join(f'"{x}"' for x in iters)}]}} ins(%a : {i}) outs(%f : {o}) {{
  ^bb0(%x: i8, %y: i32):
    %w = arith.extsi %x : i8 to i32
    %v = arith.addi %w, %y : i32
    linalg.yield %v : i32
  }} -> {o}
"""
    if div is None: return fn([("a", i)], [o], r + f"  return %s : {o}")
    q = T(oshape, "i8"); n = len(oshape)
    return fn([("a", i)], [q], r + f"""  %k = arith.constant {1.0 / div:e} : f32
  %e2 = tensor.empty() : {q}
  %g = linalg.generic {{indexing_maps = [{ident(n)}, {ident(n)}], iterator_types = [{", ".join(['"parallel"'] * n)}]}} ins(%s : {o}) outs(%e2 : {q}) {{
  ^bb0(%x: i32, %y: i8):
    %w = arith.sitofp %x : i32 to f32
    %m = arith.mulf %w, %k : f32
    %t = math.roundeven %m : f32
    %v = arith.fptosi %t : f32 to i8
    linalg.yield %v : i8
  }} -> {q}
  return %g : {q}""")
def pool(sp, k):
    n = len(sp); m = 2 + 2 * n
    # The window shape operand is folded into the map by writing the pool as reshaped input: (b, c, o0, k0, ...).
    ish = [1, 16]; im = ["d0", "d1"]
    for a in range(n): ish += [sp[a] // k, k]; im += [f"d{2 + a}", f"d{2 + n + a}"]
    return reduce(ish, [1, 16] + [s // k for s in sp], m, im, [f"d{x}" for x in range(2 + n)], ["parallel"] * (2 + n) + ["reduction"] * n, k ** n)
for k in ("avg_pool1d.default", "adaptive_avg_pool1d.default"): P[k] = pool((16,), 2)
for k in ("avg_pool2d.default", "_adaptive_avg_pool2d.default"): P[k] = pool((16, 16), 2)
for k in ("avg_pool3d.default", "_adaptive_avg_pool3d.default"): P[k] = pool((4, 16, 16), 2)
P["sum.dim_IntList"] = reduce(S, (16,), 2, ["d0", "d1"], ["d1"], ["reduction", "parallel"])
P["mean.dim"] = reduce(S, (16,), 2, ["d0", "d1"], ["d1"], ["reduction", "parallel"], 16)
P["mean.default"] = reduce(S, (1,), 3, ["d1", "d2"], ["d0"], ["parallel", "reduction", "reduction"], 256)
up = lambda: gather((8, 8), S, ["d0 floordiv 2", "d1 floordiv 2"])
P["avg_pool2d_backward.default"] = up(); P["_adaptive_avg_pool2d_backward.default"] = up()
P["col2im.default"] = reduce((4, 9, 9), (9, 9), 3, ["d0", "d1", "d2"], ["d1", "d2"], ["reduction", "parallel", "parallel"])
o = T(S, "i32")
P["cumsum.default"] = fn([("a", A)], [o], f"""  %c0 = arith.constant 0 : i32
  %e = tensor.empty() : {o}
  %f = linalg.fill ins(%c0 : i32) outs(%e : {o}) -> {o}
  %s = linalg.generic {{indexing_maps = [{amap(3, ["d2", "d1"])}, {amap(3, ["d0", "d1"])}], iterator_types = ["parallel", "parallel", "reduction"]}} ins(%a : {A}) outs(%f : {o}) {{
  ^bb0(%x: i8, %y: i32):
    %i = linalg.index 0 : index
    %j = linalg.index 2 : index
    %p = arith.cmpi sle, %j, %i : index
    %w = arith.extsi %x : i8 to i32
    %z = arith.constant 0 : i32
    %q = arith.select %p, %w, %z : i32
    %v = arith.addi %q, %y : i32
    linalg.yield %v : i32
  }} -> {o}
  return %s : {o}""")

def contraction(op, a, b, o, extra="", post="", ret=None, args=()):
    at, bt, ot = T(a, "i8"), T(b, "i8"), T(o, "i32")
    return fn([("a", at), ("b", bt), *args], [ret or ot], f"  %c0 = arith.constant 0 : i32\n  %e = tensor.empty() : {ot}\n  %f = linalg.fill ins(%c0 : i32) outs(%e : {ot}) -> {ot}\n  %m = {op}{extra} ins(%a, %b : {at}, {bt}) outs(%f : {ot}) -> {ot}\n" + (post or f"  return %m : {ot}"))
P["mm.default"] = contraction("linalg.matmul", (16, 32), (32, 16), S)
P["bmm.default"] = contraction("linalg.batch_matmul", (2, 16, 32), (2, 32, 16), (2, 16, 16))
P["bmm.default__batch1"] = contraction("linalg.batch_matmul", (1, 16, 32), (1, 32, 16), (1, 16, 16))
P["convolution.default"] = contraction("linalg.conv_2d_nhwc_hwcf", (1, 10, 10, 4), (3, 3, 4, 16), (1, 8, 8, 16), " {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}")
P["convolution_backward.default"] = contraction("linalg.conv_2d_nhwc_hwcf", (1, 10, 10, 16), (3, 3, 16, 4), (1, 8, 8, 4), " {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}")
addi = f"""  %r = linalg.generic {{indexing_maps = [{ident(2)}, {amap(2, ["d1"])}, {ident(2)}], iterator_types = ["parallel", "parallel"]}} ins(%m, %c : {o}, {T((16,), "i32")}) outs(%e : {o}) {{
  ^bb0(%x: i32, %y: i32, %z: i32):
    %v = arith.addi %x, %y : i32
    linalg.yield %v : i32
  }} -> {o}
  return %r : {o}"""
P["addmm.default"] = contraction("linalg.matmul", (16, 32), (32, 16), S, post=addi, args=[("c", T((16,), "i32"))])

want = {e["overload"][5:] for e in json.load(open("/scratch2/loren/prob-merlin-stuff/backend-verify-author/canon193.json")) if e["klass"] == "DEVICE57"}
assert want == {k for k in P if "__" not in k}, (want - set(P), set(P) - want)
for k, v in P.items(): open(f"{out}/{k}.mlir", "w").write(v)
print(len(want), "overloads,", len(P), "programs")
