# match.py SUITE OUT: rewrite a kernel suite to Merlin's calling convention, where the caller owns the output.
# Adds an iree.abi.output argument to every function and the matching buffer to every case.
import re,sys,os
S,O=(f'/scratch2/loren/iree-fair/w/kern/{x}/' for x in sys.argv[1:3]); os.makedirs(O,exist_ok=True)
k=open(S+'kernels.mlir').read(); out={}
def f(m):
    r=re.fullmatch(r'tensor<((?:\d+x)+)(i8|i32|f32)>',m[3]); out[m[1]]=(r[1][:-1].split('x'),r[2])
    return f'func.func @{m[1]}({m[2]}, %caller_out: !hal.buffer {{iree.abi.output = 0 : index}}) -> {m[3]} {{'
k=re.sub(r'func\.func @(\w+)\(([^)]*)\) -> (tensor<[^>]*>) \{',f,k); open(O+'kernels.mlir','w').write(k)
c=open(S+'cases.h').read(); names=re.findall(r'\{"(\w+)", "module\.',c); assert set(names)==set(out),set(names)^set(out)
ty={'i8':'UINT_8','i32':'SINT_32'}; h=''
def g(m):
    global h
    n=m[1]; d,t=out[n]; h+=f'static const iree_hal_dim_t O_{n}[] = {{{", ".join(d)}}};\n'
    return f'{{"{n}", "module.{n}", {int(m[2])+1}, {{{m[3]}, {{0, {len(d)}, O_{n}, IREE_HAL_ELEMENT_TYPE_{ty[t]}}}}}, 1,'
c=re.sub(r'\{"(\w+)", "module\.\w+", (\d), \{(\{.*?\})\}, 1,',g,c); open(O+'cases.h','w').write(h+c); print(len(out),'kernels')
