#!/bin/bash
# check.sh TAG: trace build of models/rn_TAG.vmfb on Spike (bitwise check + breakdown) and a plain ELF for the FPGA.
cd /scratch2/loren/iree-sota-work; source env.sh; T=$1
models/build.sh rn_$T models/rn_$T.vmfb plain > /dev/null 2>&1 &
models/build.sh rn_${T}t models/rn_$T.vmfb trace 1 > /dev/null 2>&1; LD_LIBRARY_PATH=$RV/lib timeout 90 $RV/bin/spike -m16384 --isa=rv64gc_zicntr --extension=gemmini models/elf/rn_${T}t.elf > models/rn_$T.spike.log 2>&1
wait; grep -aE '^(INVOKE|CHECK)' models/rn_$T.spike.log; python3 models/bd.py models/rn_$T.spike.log | head -${2:-24}
