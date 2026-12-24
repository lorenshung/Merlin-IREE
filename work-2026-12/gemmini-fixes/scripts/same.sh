#!/bin/bash
# same.sh OLDVER NEWVER: compile the kernel suites, the op kernels, ResNet and TinyLlama with NEWVER, and compare each function's assembly with OLDVER's.
cd /scratch2/loren/iree-sota-work; O=$1 N=$2
C1=iree-preprocessing-convert-1x1-filter-conv2d-to-matmul,iree-linalg-ext-convert-attention-to-online-attention,iree-linalg-ext-decompose-attention,iree-linalg-ext-decompose-aggregated-ops
k() { export TMPDIR=$PWD/tmp BANK=4096 ACC=1024 CONV=$C1 IREELIB=$PWD/cov/v${N}lib IREEC=$PWD/cov/v${N}lib/iree-compile; mkdir -p kern/$2.d
  bash compile_rv.sh $1 kern/$2.vmfb --iree-llvmcpu-use-fast-min-max-ops --iree-hal-dump-executable-files-to=kern/$2.d > kern/$2.log 2>&1 || echo "$2 compile failed"; }
k kern/$S1/kernels.mlir v${N}s & k kern/canon/kernels.mlir v${N}c & k kern/$S2/kernels.mlir ops_v$N &
bash models/c.sh resnet $N rn$N & bash models/c.sh tiny $N tiny$N & wait
T=$N; cmpdir() { d=$(diff <(cat $1.d/*linked*64.s) <(sed "s#$(basename $2)\.d#$(basename $1).d#g" $2.d/*linked*64.s) | grep -c '^[<>]'); echo "$2 lines $(cat $2.d/*linked*64.s | wc -l) differing $d"; }  # version names must have equal length
cmpdir kern/v${O}s kern/v${N}s & cmpdir kern/v${O}c kern/v${N}c & cmpdir kern/ops_v$O kern/ops_v$N & cmpdir models/full/rn$O models/full/rn$N & cmpdir models/full/tiny$O models/full/tiny$N & wait
