#!/bin/bash
# count.sh LIBDIR BINDIR TAG SUITE: compile each program of kern/SUITE alone, 12 at a time, and count its Gemmini instructions.
cd /scratch2/loren/iree-fair/w; export IREELIB=$1 IREEC=$2/iree-compile T=$PWD/kern/own-$3 S=$PWD/kern/$4 TMPDIR=$PWD/tmp; rm -rf $T; mkdir -p $T
python3 - $S/kernels.mlir $T <<'P'
import re,sys
t=open(sys.argv[1]).read(); names=re.findall(r'func\.func @((?:own|sm|lg|odd)_\w+)\(',t)
names=[n for n in names if not n.endswith('_body')]
parts=re.split(r'(?=\n  (?:"func\.func"\(\) <\{sym_name = "\w+_body"|func\.func private @\w+_body))',t[t.index('{')+1:t.rindex('}')])
for p in parts:
    n=[x for x in names if f'func.func @{x}(' in p]
    if n: open(f'{sys.argv[2]}/{n[0]}.mlir','w').write('module {'+p+'\n}\n')
P
one() { n=$(basename $1 .mlir); d=$T/$n; mkdir -p $d
  if timeout 100 bash compile_rv.sh $1 $d/m.vmfb $FLAGS --iree-hal-dump-executable-files-to=$d > $d/log 2>&1; then echo "$n ok $(cat $d/*.s 2>/dev/null | grep -cE '^\s+(gemmini|\.insn.*0x7b|custom)')"; else echo "$n FAIL $(grep -m1 -oE 'error: .*|Assertion .*|LLVM ERROR.*' $d/log | cut -c1-120)"; fi; }
export -f one; ls $T/*.mlir | xargs -P12 -I{} bash -c 'one {}' | sort > $T/summary
echo "$3: $(wc -l < $T/summary) programs, $(grep -c ' ok ' $T/summary) compile, $(awk '$2=="ok" && $3>0' $T/summary | wc -l) use Gemmini"
