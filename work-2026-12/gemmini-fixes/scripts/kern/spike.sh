#!/bin/bash
# spike.sh VMFB CASEDIR TAG: bitwise check on Spike, one shard per case group, cold invoke only.
set -uo pipefail
source /scratch2/loren/iree-sota-work/env.sh; cd $W/kern
V=$1; C=$2; T=$3; N=$(grep -c 'module\.' $C/cases.h)
one() { s=$1; mkdir -p shard/$T-$s; python3 shard.py $C/cases.h $s $S shard/$T-$s/cases.h
  ./build.sh $T-s$s shard/$T-$s $V plain 0 > shard/$T-$s/build.log 2>&1 || { echo "shard $s build failed"; return; }
  LD_LIBRARY_PATH=$RV/lib timeout ${TMO:-280} $RV/bin/spike -m16384 --isa=rv64gc_zicntr --extension=gemmini elf/$T-s$s.elf > shard/$T-$s/spike.log 2>&1
  r=$?; grep '^CHECK' shard/$T-$s/spike.log | cut -d' ' -f1-3; [ $r = 0 ] || echo "shard $s rc $r: $(tail -1 shard/$T-$s/spike.log | cut -c1-200)"; }
S=${SHARDS:-8}; for s in $(seq 0 $((S-1))); do one $s & done | sort > shard/$T.summary
cat shard/$T.summary; echo "pass $(grep -c ' 0$' shard/$T.summary) / $N"
