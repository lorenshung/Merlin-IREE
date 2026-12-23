"""attn.py OUTDIR: one fp32 SmolVLA vision-attention head, as IREE's attention op and as matmul + softmax + matmul."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/src")
import numpy as np
import gen_kernels as g

B, L, K, D = 1, int(os.environ.get("L", 256)), 64, 64
Q, V, M, O = (g.t(x, "f32") for x in ([B, L, K], [B, D, L], [B, L, L], [B, L, D]))
SIG = f"(%q: {Q}, %k: {Q}, %v: {V}, %m: {M}) -> {O}"


def whole(fn):
    m = "affine_map<(b,m,n,k,l) -> "
    return f"""
  func.func @{fn}{SIG} {{
    %s = arith.constant 0.125 : f32
    %e = tensor.empty() : {O}
    %r = iree_linalg_ext.attention {{indexing_maps = [{m}(b,m,k)>, {m}(b,l,k)>, {m}(b,n,l)>, {m}()>, {m}(b,m,l)>, {m}(b,m,n)>]}}
      ins(%q, %k, %v, %s, %m : {Q}, {Q}, {V}, f32, {M}) outs(%e : {O}) {{
    ^bb0(%x: f32):
      iree_linalg_ext.yield %x : f32
    }} -> {O}
    return %r : {O}
  }}"""


def split(fn):
    c = lambda a, b, o: f'indexing_maps = [affine_map<(b,m,n,k) -> {a}>, affine_map<(b,m,n,k) -> {b}>, affine_map<(b,m,n,k) -> {o}>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]'
    mac = "\n    ^bb0(%x: f32, %y: f32, %a: f32):\n      %p = arith.mulf %x, %y : f32\n      %t = arith.addf %a, %p : f32\n      linalg.yield %t : f32\n    }"
    i = "affine_map<(b,m,n) -> (b,m,n)>"
    return f"""
  func.func @{fn}{SIG} {{
    %z = arith.constant 0.0 : f32
    %s = arith.constant 0.125 : f32
    %e1 = tensor.empty() : {M}
    %f1 = linalg.fill ins(%z : f32) outs(%e1 : {M}) -> {M}
    %w = linalg.generic {{{c('(b,m,k)', '(b,n,k)', '(b,m,n)')}}} ins(%q, %k : {Q}, {Q}) outs(%f1 : {M}) {{{mac} -> {M}
    %u = linalg.generic {{indexing_maps = [{i}, {i}, {i}], iterator_types = ["parallel", "parallel", "parallel"]}} ins(%w, %m : {M}, {M}) outs(%e1 : {M}) {{
    ^bb0(%x: f32, %y: f32, %o: f32):
      %p = arith.mulf %x, %s : f32
      %t = arith.addf %p, %y : f32
      linalg.yield %t : f32
    }} -> {M}
    %h = linalg.softmax dimension(2) ins(%u : {M}) outs(%e1 : {M}) -> {M}
    %e2 = tensor.empty() : {O}
    %f2 = linalg.fill ins(%z : f32) outs(%e2 : {O}) -> {O}
    %r = linalg.generic {{{c('(b,m,k)', '(b,n,k)', '(b,m,n)')}}} ins(%h, %v : {M}, {V}) outs(%f2 : {O}) {{{mac} -> {O}
    return %r : {O}
  }}"""


def build():
    ins = [(4001, [B, L, K], "f32"), (4002, [B, L, K], "f32"), (4003, [B, D, L], "f32"), (4004, [B, L, L], "f32")]
    def ref():
        q, k, v, m = (g.mk(s, sh, "f32").astype(np.float64) for s, sh, _ in ins)
        w = q @ k.transpose(0, 2, 1) * .125 + m
        h = np.exp(w - w.max(-1, keepdims=True)); h /= h.sum(-1, keepdims=True)
        return [(h @ v.transpose(0, 2, 1)).astype(np.float32)]
    for n, f in (("att_op", whole), ("att_split", split)):
        g.case(n, "F", "attention", ins, [[B, L, D]], "f32", 2 * B * L * L * K, f(n), ref)


g.build_cases = build
g.main()
