# sweep.py OUTDIR NVAR SHAPE...: write one module per tile choice (t0..tN) covering every shape, plus cases.h.
# Every module compiles with its own MERLIN_GEMMINI_TILE_OVERRIDE, so one board job compares all tiles.
import re,sys,os
import numpy as np
W='/scratch2/loren/iree-fair/w/'
out=W+sys.argv[1]; nv=int(sys.argv[2]); os.makedirs(out,exist_ok=True)
conv={'conv_56_64':(12544,64,576),'conv_28_128':(3136,128,1152),'conv_14_256':(784,256,2304)}
def traced(tag):
    d={}
    for l in open(W+f'kern/{tag}.log'):
        m=re.match(r'\[loopws\] matmul (\d+)x(\d+)x(\d+) \(.*?\) I=(\d+) J=(\d+) K=(\d+)',l)
        if m: v=list(map(int,m.groups())); k=tuple(v[:3]); d[k]=tuple(max(a,b) for a,b in zip(d.get(k,(0,0,0)),v[3:]))
    return d
old={**traced('taFD'),**traced('tsFD')}; new={**traced('taG7'),**traced('tsG7')}
srcs=[(open(W+f'kern/{s}/kernels.mlir').read(),open(W+f'kern/{s}/cases.h').read()) for s in ('suite-ab','suite-shp')]
fns={}; case={}; dims={}
for k,c in srcs:
    for m in re.finditer(r'  func\.func @(\w+)\((.*?\n  }\n)',k,re.S): fns[m[1]]=m[0]
    pre='P%d'%len(dims)
    for m in re.finditer(r'static const iree_hal_dim_t (\w+)\[\] = .*?;',c): dims[(pre,m[1])]=m[0]
    for m in re.finditer(r'  \{"(\w+)", "module\.\w+".*',c): case[m[1]]=(pre,m[0])
def key(n):
    if n in conv: return conv[n]
    t=re.search(r'%a: tensor<(\d+)x(\d+)xi8>, %b: tensor<\d+x(\d+)xi8>',fns[n]); return int(t[1]),int(t[3]),int(t[2])
up=lambda a:-(-a//16)
def tiles(k):
    M,N,K=map(up,k); c=[new[k],old[k]]
    ex=os.environ.get('TILES')
    if ex:
        for t in ex.split(): I,J,Q=map(int,t.split(',')); c.append((min(I,M),min(J,N),min(Q,K)))
    for I,J in [] if ex else [(8,4),(6,4),(4,4),(4,8),(2,8),(2,16),(1,16),(1,8),(16,2),(5,6),(3,8),(2,12),(1,32),(1,12),(1,24),(2,4),(3,4),(1,4),(4,6),(3,10)]:
        i,j=min(I,M),min(J,N); q=min(512//(i+j),K); c.append((i,j,q))
    u=[]
    for t in c:
        if t not in u and t[0]*t[1]<=32 and (t[0]+t[1])*t[2]<=512: u.append(t)
    return u[:nv]
names=sys.argv[3:]; T={n:tiles(key(n)) for n in names}
for v in range(nv):
    b=''.join(fns[n] for n in names if v<len(T[n]))
    open(f'{out}/t{v}.mlir','w').write(f'module @t{v} {{\n{b}}}\n')
    open(f'{out}/t{v}.ovr','w').write(';'.join(','.join(map(str,key(n)))+':'+','.join(map(str,T[n][v])) for n in names if v<len(T[n])))
h='';cs='';cnt=0
for n in names:
    pre,l=case[n]
    for s in dict.fromkeys(re.findall(r'S\d+_\d+',l)): 
        d=dims[(pre,s)].replace(s,pre+s)
        if d not in h: h+=d+'\n'
    l=re.sub(r'(S\d+_\d+)',pre+r'\1',l)
    for v,t in enumerate(T[n]):
        cs+=re.sub(r'\{"\w+", "module\.',f'{{"{n}__{t[0]}_{t[1]}_{t[2]}", "t{v}.',l,count=1)+'\n'; cnt+=1
open(f'{out}/cases.h','w').write(h+'static const kcase_t CASES[] = {\n'+cs+'};\n#define NCASES %d\n'%cnt)
print(cnt,'cases')
for n in names: print(n,key(n),T[n])
