#!/bin/bash
# spike.sh NAME VMFB [CHECKTAG]: link a ResNet with step times and run it on Spike.
cd /scratch2/loren/iree-fair/w; source env.sh; models/build.sh $1 $2 trace 1 > tmp/b-$1 2>&1 || { tail -3 tmp/b-$1; exit 1; }
LD_LIBRARY_PATH=$RV/lib timeout 100 $RV/bin/spike -m16384 --isa=rv64gc_zicntr --extension=gemmini models/elf/$1.elf > models/$1.spike.log 2>&1
echo "$1 $(grep -aE '^(INVOKE|CHECK)' models/$1.spike.log | cut -c1-200 | tr '\n' ' ')"
