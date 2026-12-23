#!/bin/bash
# lit.sh: run the Gemmini plugin's lit tests with the October build and with cbuild, in parallel.
W=/scratch2/loren/iree-sota-work; T=$W/src/iree-latest/source/Merlin-IREE/compiler/src/merlin/Dialect/Gemmini/Transforms/tests
O=/scratch2/loren/prob-merlin-stuff/iree/results/fixW/build-numerics; X=$(mktemp -d -p /tmp/claude-2629/s/331549811941/scratchpad); mkdir $X/bin; ln -s /usr/bin/FileCheck-18 $X/bin/FileCheck
one() { b=$1; f=$2; n=$(basename $f .mlir); t=$X/$n.$(basename $b)
  python3 - $f $t > $t.sh <<'P'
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
  if (cd $X; LD_LIBRARY_PATH=$b/lib PATH=$b/tools:$X/bin:$PATH timeout 60 bash $t.sh > $t.log 2>&1); then echo "$n $(basename $b) ok"; else echo "$n $(basename $b) FAIL"; fi; }
for f in $T/*.mlir; do for b in $O $W/cbuild; do one $b $f & done; done | sort; echo "logs $X"
