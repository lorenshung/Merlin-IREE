"""cmpd.py OLD.d NEW.d: which linked steps differ between two compiles, ignoring step numbers."""
import re,sys,glob,collections
def load(d):
    c=collections.Counter(); ex={}
    for f in glob.glob(d+'/configured_module_*.mlir'):
        t=re.sub(r'(async_)?dispatch_\d+','dispatch_N',open(f).read()); t=re.sub(r'__hoisted_tensor_\w+','H',t)
        n=re.search(r'dispatch_\d+_?(\S*?)\.mlir',f); n=n.group(1) if n else f
        m=re.search(r'func\.func @\S*?dispatch_N_(\w+)',t); k=hash(t); c[k]+=1; ex[k]=m.group(1) if m else f
    return c,ex
a,ea=load(sys.argv[1]); b,eb=load(sys.argv[2])
A=collections.Counter(); B=collections.Counter()
for k,n in (a-b).items(): A[ea[k]]+=n
for k,n in (b-a).items(): B[eb[k]]+=n
print(sys.argv[2], 'steps',sum(a.values()),sum(b.values()),'same',sum((a&b).values()))
for k,n in A.items(): print('  - ',n,k)
for k,n in B.items(): print('  + ',n,k)
