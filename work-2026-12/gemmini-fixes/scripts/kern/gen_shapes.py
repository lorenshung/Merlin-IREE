"""gen_shapes.py: write suite-shp, the int8 matmul shapes of SmolVLA and TinyLlama, with exact NumPy references."""
import numpy as np
W='/scratch2/loren/iree-fair/w/kern/suite-shp/'
S=[(1024,768,768),(1024,768,3072),(241,960,320),(241,960,960),(241,960,2560),(50,720,2048),(50,720,960),(50,720,320),(50,2048,720),(241,320,320),(16,2048,256),(16,2048,2048)]
def gen(seed,n):
    i=np.arange(n,dtype=np.uint64); z=np.uint64((seed*0x100000001B3+0x9E3779B97F4A7C15)%2**64)+i
    z=(z^(z>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9); z=(z^(z>>np.uint64(27)))*np.uint64(0x94D049BB133111EB); z^=z>>np.uint64(31)
    return ((z>>np.uint64(33))%np.uint64(256)).astype(np.int64)-128
m='module {\n';d=[];r=[]
for k,(M,K,N) in enumerate(S):
    n=f's_{M}_{K}_{N}'; a,b=(1<<32)+2*k+1,(1<<32)+2*k+2
    o=(gen(a,M*K).reshape(M,K).astype(np.float64)@gen(b,K*N).reshape(K,N).astype(np.float64)).astype(np.int64).ravel()
    cs=int((o*((np.arange(o.size)%65521)+1)).sum())%2**64
    m+=f'''  func.func @{n}(%a: tensor<{M}x{K}xi8>, %b: tensor<{K}x{N}xi8>) -> tensor<{M}x{N}xi32> {{
    %z = arith.constant 0 : i32
    %e = tensor.empty() : tensor<{M}x{N}xi32>
    %f = linalg.fill ins(%z : i32) outs(%e : tensor<{M}x{N}xi32>) -> tensor<{M}x{N}xi32>
    %r = linalg.matmul ins(%a, %b : tensor<{M}x{K}xi8>, tensor<{K}x{N}xi8>) outs(%f : tensor<{M}x{N}xi32>) -> tensor<{M}x{N}xi32>
    return %r : tensor<{M}x{N}xi32>
  }}
'''
    d+=[f'static const iree_hal_dim_t S{k}_0[] = {{{M}, {K}}};',f'static const iree_hal_dim_t S{k}_1[] = {{{K}, {N}}};']
    r.append(f'  {{"{n}", "module.{n}", 2, {{{{{a}ull, 2, S{k}_0, IREE_HAL_ELEMENT_TYPE_SINT_8}}, {{{b}ull, 2, S{k}_1, IREE_HAL_ELEMENT_TYPE_SINT_8}}}}, 1, 0, {{{cs}ull}}, 1}},')
open(W+'kernels.mlir','w').write(m+'}\n')
open(W+'cases.h','w').write('\n'.join(d+['static const kcase_t CASES[] = {']+r+['};',f'#define NCASES {len(S)}','']))
