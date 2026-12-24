"""cmpasm.py OLD.d NEW.d: compare the machine code of each dispatch, ignoring step numbers and labels."""
import re,sys,glob,collections
def load(d):
    c=collections.Counter();n=0
    for f in glob.glob(d+'/*linked*.s'):
        cur=None;body=[]
        def end():
            if cur and '_dispatch_' in cur: c[(re.sub(r'.*dispatch_\d+_?','',cur),hash(tuple(body)))]+=1
        for l in open(f):
            m=re.match(r'"?([A-Za-z_$][\w$.]*)"?:',l)
            if m and not l.startswith('.L'): end(); cur=m[1]; body=[]
            elif re.match(r'\s+[a-z]',l): body.append(re.sub(r'\.L\w+','L',l.split('#')[0].strip()))
        end()
    return c
a,b=load(sys.argv[1]),load(sys.argv[2]); same=sum((a&b).values())
print(sys.argv[2],'functions',sum(a.values()),sum(b.values()),'identical',same)
def show(x,s):
    t=collections.Counter()
    for (k,_),n in x.items(): t[k]+=n
    for k,n in t.most_common(14): print('  ',s,n,k)
show(a-b,'-'); show(b-a,'+')
