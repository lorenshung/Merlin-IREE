#!/bin/bash
# lit.sh VER: run every plugin lit test of the working tree with cov/vVERlib, 16 at a time.
W=/scratch2/loren/iree-fair/w; L=$W/cov/v$1lib; T=/scratch2/loren/iree-fair/repo/compiler/src/merlin/Dialect/Gemmini/Transforms/tests; X=$W/tmp/lit$1; rm -rf $X; mkdir -p $X/bin; ln -sf /usr/bin/FileCheck-18 $X/bin/FileCheck
one() { n=$(basename $1 .mlir); python3 - $1 $X/$n > $X/$n.sh <<'P'
import re,sys
out=[];cur=''
for l in open(sys.argv[1]):
    m=re.match(r'// RUN:\s?(.*)',l)
    if m:
        cur+=m[1]
        if cur.endswith('\\'): cur=cur[:-1]; continue
        out.append(cur.replace('%s',sys.argv[1]).replace('%t',sys.argv[2]+'.tmp')); cur=''
print('set -o pipefail\n'+' && \\\n'.join('( '+c+' )' for c in out))
P
LD_LIBRARY_PATH=$L PATH=$L:$X/bin:$PATH timeout 60 bash $X/$n.sh > $X/$n.log 2>&1 && echo "ok $n" || echo "FAIL $n"; }
export -f one; export X L; ls $T/*.mlir | xargs -P16 -I{} bash -c 'one {}' | sort > $X/summary; grep FAIL $X/summary; echo "$(grep -c ok $X/summary) of $(wc -l < $X/summary) pass"
