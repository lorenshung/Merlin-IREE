#!/bin/bash
# cmp.sh LIBVER: per-ending instruction count and exact output check.
cd /scratch2/loren/iree-sota-work; /usr/bin/python3 models/tails/gen.py >/dev/null; [ -n "$2" ] || bash models/tails/run.sh $1 > /dev/null
paste -d' ' models/tails/want.txt <(grep -a '^CHECK' models/tails/t$1.spike | grep -o 'fnv=.*' | cut -c5-) > models/tails/t$1.cmp
python3 - $1 <<'P'
import re,sys,collections
t=collections.defaultdict(list)
for l in open(f'models/tails/t{sys.argv[1]}.spike',errors='ignore'):
    m=re.match(r'PERFX,(\d+),(\d+),(\d+),.*?,main\S*?dispatch_(\d+)_(\S+)',l)
    if m: t[int(m[1])]=(int(m[3])-int(m[2]),m[4],m[5])
for l in open(f'models/tails/t{sys.argv[1]}.cmp'): n,a,b=l.split(); print(f'{n:10s}','ok' if a==b else 'WRONG')
for k in sorted(t): print(k,*t[k])
P
