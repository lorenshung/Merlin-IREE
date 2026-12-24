"""gen_batch.py: write suite-bat, batch matmuls of small heads with exact NumPy references."""
import os
import numpy as np
W = '/scratch2/loren/iree-fair/w/kern/suite-bat/'
R = '''    %e8 = tensor.empty() : tensor<{T}xi8>
    %si = arith.constant {S} : f32
    %so = arith.constant 4.0 : f32
    %zp = arith.constant 0.0 : f32
    %lo = arith.constant {LO} : f32
    %hi = arith.constant 127.0 : f32
    %q = linalg.generic {{indexing_maps = [affine_map<(b,m,n)->(b,m,n)>, affine_map<(b,m,n)->(b,m,n)>], iterator_types = ["parallel","parallel","parallel"]}} ins(%r : tensor<{T}xi32>) outs(%e8 : tensor<{T}xi8>) {{
    ^bb0(%i: i32, %o: i8):
      %0 = arith.sitofp %i : i32 to f32
      %1 = arith.mulf %0, %si : f32
      %2 = arith.divf %1, %so : f32
      %3 = math.roundeven %2 : f32
      %4 = arith.addf %3, %zp : f32
      %5 = arith.maximumf %4, %lo : f32
      %6 = arith.minimumf %5, %hi : f32
      %7 = arith.fptosi %6 : f32 to i8
      linalg.yield %7 : i8
    }} -> tensor<{T}xi8>
    return %q : tensor<{T}xi8>
'''
def func(n, B, M, K, N, r, start):
    T = f'{B}x{M}x{N}'; t = 'i8' if r else 'i32'; s = f'''  func.func @{n}(%a: tensor<{B}x{M}x{K}xi8>, %b: tensor<{B}x{K}x{N}xi8>) -> tensor<{T}x{t}> {{
    %z = arith.constant {start} : i32
    %e = tensor.empty() : tensor<{T}xi32>
    %f = linalg.fill ins(%z : i32) outs(%e : tensor<{T}xi32>) -> tensor<{T}xi32>
    %r = linalg.batch_matmul ins(%a, %b : tensor<{B}x{M}x{K}xi8>, tensor<{B}x{K}x{N}xi8>) outs(%f : tensor<{T}xi32>) -> tensor<{T}xi32>
'''
    return s + (R.format(T=T, S=r[0], LO=r[1]) if r else f'    return %r : tensor<{T}xi32>\n') + '  }\n'
def transposed(n, B, M, K, N):
    return func(n, B, M, K, N, None, 0).replace(f'-> tensor<{B}x{M}x{N}xi32> {{', f'-> tensor<{B}x{N}x{M}xi8> {{', 1).replace(f'    return %r : tensor<{B}x{M}x{N}xi32>', f'''    %s = arith.constant 7 : i32
    %t = tensor.empty() : tensor<{B}x{N}x{M}xi8>
    %q = linalg.generic {{indexing_maps = [affine_map<(b,n,m)->(b,m,n)>, affine_map<(b,n,m)->(b,n,m)>], iterator_types = ["parallel","parallel","parallel"]}} ins(%r : tensor<{B}x{M}x{N}xi32>) outs(%t : tensor<{B}x{N}x{M}xi8>) {{
    ^bb0(%i: i32, %o: i8):
      %0 = arith.shrsi %i, %s : i32
      %1 = arith.trunci %0 : i32 to i8
      linalg.yield %1 : i8
    }} -> tensor<{B}x{N}x{M}xi8>
    return %q : tensor<{B}x{N}x{M}xi8>''')
def twice(n, B, M, K, N):
    return func(n, B, M, K, N, None, 0).replace(f'    return %r : tensor<{B}x{M}x{N}xi32>', f'''    %w = tensor.empty() : tensor<{B}x{M}x{N}xi32>
    %q = linalg.generic {{indexing_maps = [affine_map<(b,m,n)->(b,m,n)>, affine_map<(b,m,n)->(m,b,n)>, affine_map<(b,m,n)->(b,m,n)>], iterator_types = ["parallel","parallel","parallel"]}} ins(%r, %r : tensor<{B}x{M}x{N}xi32>, tensor<{B}x{M}x{N}xi32>) outs(%w : tensor<{B}x{M}x{N}xi32>) {{
    ^bb0(%i: i32, %j: i32, %o: i32):
      %0 = arith.subi %i, %j : i32
      linalg.yield %0 : i32
    }} -> tensor<{B}x{M}x{N}xi32>
    return %q : tensor<{B}x{M}x{N}xi32>''')
def two(n, B, M, K, N):
    return func(n, B, M, K, N, None, 0).replace(f'    return %r : tensor<{B}x{M}x{N}xi32>', f'''    %r2 = linalg.batch_matmul ins(%a, %b : tensor<{B}x{M}x{K}xi8>, tensor<{B}x{K}x{N}xi8>) outs(%r : tensor<{B}x{M}x{N}xi32>) -> tensor<{B}x{M}x{N}xi32>
    %s = arith.constant 3 : i32
    %q = linalg.generic {{indexing_maps = [affine_map<(b,m,n)->(b,m,n)>, affine_map<(b,m,n)->(b,m,n)>, affine_map<(b,m,n)->(b,m,n)>], iterator_types = ["parallel","parallel","parallel"]}} ins(%r, %r2 : tensor<{B}x{M}x{N}xi32>, tensor<{B}x{M}x{N}xi32>) outs(%e : tensor<{B}x{M}x{N}xi32>) {{
    ^bb0(%i: i32, %j: i32, %o: i32):
      %0 = arith.muli %j, %s : i32
      %1 = arith.subi %i, %0 : i32
      linalg.yield %1 : i32
    }} -> tensor<{B}x{M}x{N}xi32>
    return %q : tensor<{B}x{M}x{N}xi32>''')
def unrolled(n, B, M, K, N, order):
    s = f'''  func.func @{n}(%a: tensor<{B}x{M}x{K}xi8>, %b: tensor<{B}x{K}x{N}xi8>) -> tensor<{B}x{M}x{N}xi32> {{
    %z = arith.constant 0 : i32
    %e = tensor.empty() : tensor<{M}x{N}xi32>
    %f = linalg.fill ins(%z : i32) outs(%e : tensor<{M}x{N}xi32>) -> tensor<{M}x{N}xi32>
    %o0 = tensor.empty() : tensor<{B}x{M}x{N}xi32>
'''
    for i, (dst, src) in enumerate(order):
        s += f'''    %a{i} = tensor.extract_slice %a[{src},0,0] [1,{M},{K}] [1,1,1] : tensor<{B}x{M}x{K}xi8> to tensor<{M}x{K}xi8>
    %b{i} = tensor.extract_slice %b[{src},0,0] [1,{K},{N}] [1,1,1] : tensor<{B}x{K}x{N}xi8> to tensor<{K}x{N}xi8>
    %m{i} = linalg.matmul ins(%a{i}, %b{i} : tensor<{M}x{K}xi8>, tensor<{K}x{N}xi8>) outs(%f : tensor<{M}x{N}xi32>) -> tensor<{M}x{N}xi32>
    %o{i+1} = tensor.insert_slice %m{i} into %o{i}[{dst},0,0] [1,{M},{N}] [1,1,1] : tensor<{M}x{N}xi32> into tensor<{B}x{M}x{N}xi32>
'''
    return s + f'    return %o{len(order)} : tensor<{B}x{M}x{N}xi32>\n  }}\n'
def gen(seed, n):
    i = np.arange(n, dtype=np.uint64); z = np.uint64((seed * 0x100000001B3 + 0x9E3779B97F4A7C15) % 2**64) + i
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); z ^= z >> np.uint64(31)
    v = z >> np.uint64(33)
    return (v % np.uint64(256)).astype(np.int64) - 128 if seed & (1 << 32) else (v % np.uint64(31)).astype(np.int64) - 15
C = [('b_raw', 5, 16, 64, 16, None, 0), ('b_uneven', 7, 13, 37, 21, None, 0), ('b_edge', 3, 64, 80, 64, None, 0),
     ('b_over', 3, 65, 80, 64, None, 0), ('b_big', 2, 128, 256, 128, None, 0), ('b_start', 200, 16, 32, 48, None, 1234),
     ('b_scaled', 32, 16, 64, 16, ('0.0078125', '-128.0'), 0), ('b_scaled3', 9, 48, 64, 33, ('0.013', '-128.0'), 0),
     ('b_relu', 32, 16, 16, 64, ('0.03125', '0.0'), 0), ('b_startscaled', 6, 48, 64, 48, ('0.0117', '-128.0'), -500),
     ('b_one', 1, 16, 64, 16, None, 0), ('b_row', 9, 1, 64, 64, None, 0), ('b_longk', 3, 32, 3000, 32, None, 0),
     ('t_transposed', 200, 48, 64, 32, None, 0), ('w_twice', 40, 40, 64, 48, None, 0),
     ('x_two', 8, 16, 64, 32, None, 0),
     ('u_reversed', 6, 16, 64, 16, [(i, i) for i in reversed(range(6))], 0), ('u_permuted', 4, 16, 64, 16, [(0, 1), (1, 0), (2, 2), (3, 3)], 0),
     ('u_twice', 3, 16, 64, 16, [(0, 0), (1, 1), (2, 0), (2, 2)], 0)]
os.makedirs(W, exist_ok=True); mlir = 'module {\n'; dec = []; rows = []
for k, (n, B, M, K, N, r, st) in enumerate(C):
    sa, sb = (1 << 32) + 2 * k + 1, (1 << 32) + 2 * k + 2
    A = gen(sa, B * M * K).reshape(B, M, K); D = gen(sb, B * K * N).reshape(B, K, N); o = A @ D + st
    if n[0] == 't':
        mlir += transposed(n, B, M, K, N); o = ((o >> 7).transpose(0, 2, 1)).astype(np.int8).astype(np.int64)
    elif n[0] == 'x':
        mlir += two(n, B, M, K, N); o = o - 6 * o
    elif n[0] == 'w':
        mlir += twice(n, B, M, K, N); o = o - o.transpose(1, 0, 2)
    elif n[0] == 'u':
        mlir += unrolled(n, B, M, K, N, r); p = np.zeros_like(o)
        for dst, src in r: p[dst] = A[src] @ D[src]
        o = p
    else:
        mlir += func(n, B, M, K, N, r, st)
        if r:
            f = np.float32; x = np.rint(o.astype(f) * f(r[0]) / f(4)); o = np.minimum(np.maximum(x, f(r[1])), f(127)).astype(np.int64)
    o = o.ravel(); cs = int((o * ((np.arange(o.size) % 65521) + 1)).sum()) % 2**64
    dec += [f'static const iree_hal_dim_t S{k}_0[] = {{{B}, {M}, {K}}};', f'static const iree_hal_dim_t S{k}_1[] = {{{B}, {K}, {N}}};']
    rows.append(f'  {{"{n}", "module.{n}", 2, {{{{{sa}ull, 3, S{k}_0, IREE_HAL_ELEMENT_TYPE_SINT_8}}, {{{sb}ull, 3, S{k}_1, IREE_HAL_ELEMENT_TYPE_SINT_8}}}}, 1, 0, {{{cs}ull}}, 1}},')
open(W + 'kernels.mlir', 'w').write(mlir + '}\n')
open(W + 'cases.h', 'w').write('\n'.join(dec + ['static const kcase_t CASES[] = {'] + rows + ['};', f'#define NCASES {len(C)}', '']))
