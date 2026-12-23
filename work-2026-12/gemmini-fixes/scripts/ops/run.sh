#!/bin/bash
# run.sh NAME IN.mlir OUTDIR: compile one op program for RISC-V plus Gemmini and count Gemmini instructions.
W=/scratch2/loren/iree-sota-work; N=$1; O=$3/$N; mkdir -p $O
export BANK=4096 ACC=1024 CONV=${CONV-iree-preprocessing-convert-1x1-filter-conv2d-to-matmul}
if timeout 100 bash $W/compile_rv.sh $2 $O/m.vmfb --iree-hal-dump-executable-intermediates-to=$O > $O/log 2>&1; then
  g=$(cat $O/*.s 2>/dev/null | grep -cE '^\s+gemmini'); echo "$N ok $g"
else echo "$N FAIL $(grep -m1 -oE 'error: .*' $O/log | cut -c1-140)"; fi
