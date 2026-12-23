"""fp32.py OUTDIR: fp32 matmul kernels, by weight layout and register tile. Inputs are small integers, so results are exact."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/src")
import numpy as np
import gen_kernels as g


def matmul(fn, M, K, N, transposed, tile, cache):
    a, b, o = (g.t(x, "f32") for x in (([M, K], [N, K], [M, N]) if transposed else ([1, M, K], [1, K, N], [1, M, N])))
    attr = ""
    if tile:
        c = f"cache_parallel = [0, {cache[0]}, {cache[1]}, 0], distribution = [0, {cache[0]}, {cache[1]}, 0]"
        low = f"#iree_cpu.lowering_config<{c}, vector_common_parallel = [1, {tile[0]}, {tile[1]}, 0], vector_reduction = [0, 0, 0, 1]>"
        if transposed:
            low = low.replace("[0, ", "[", 2).replace("[1, ", "[", 1).replace("[0, 0, 0, 1]", "[0, 0, 1]")
        attr = f"{{compilation_info = #iree_codegen.compilation_info<lowering_config = {low}, translation_info = <pipeline = #iree_cpu.pipeline<DoubleTilingExpert>, {{enable_loop_peeling}}>>}} "
    if transposed:
        maps = "affine_map<(m,n,k) -> (m,k)>, affine_map<(m,n,k) -> (n,k)>, affine_map<(m,n,k) -> (m,n)>"
        op = (f'linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel", "parallel", "reduction"]}} ins(%a, %b : {a}, {b}) outs(%f : {o}) '
              + (f"attrs = {attr}" if attr else "") + "{\n    ^bb0(%x: f32, %y: f32, %s: f32):\n      %p = arith.mulf %x, %y : f32\n      %q = arith.addf %s, %p : f32\n      linalg.yield %q : f32\n    }" + f" -> {o}")
    else:
        op = f"linalg.batch_matmul {attr}ins(%a, %b : {a}, {b}) outs(%f : {o}) -> {o}"
    return f"""
  func.func @{fn}(%a: {a}, %b: {b}) -> {o} {{
    %z = arith.constant 0.0 : f32
    %e = tensor.empty() : {o}
    %f = linalg.fill ins(%z : f32) outs(%e : {o}) -> {o}
    %r = {op}
    return %r : {o}
  }}"""


def build():
    M, K, N = 16, 2048, 8000
    for name, tr, tile in (("lm_now", 0, None), ("lm_4x4", 0, (4, 4)), ("lm_t_now", 1, None), ("lm_t_4x4", 1, (4, 4))):
        lead = [] if tr else [1]
        ins = [(3001, lead + [M, K], "f32"), (3002 + tr, [N, K] if tr else [1, K, N], "f32")]

        def ref(ins=ins, tr=tr):
            a, b = (g.mk(s, sh, "f32") for s, sh, _ in ins)
            return [a @ (b.T if tr else b)]
        g.case(name, "F", "matmul", ins, [lead + [M, N]], "f32", M * K * N, matmul(name, M, K, N, tr, tile, (16, 16)), ref)


g.build_cases = build
g.main()
