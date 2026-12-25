#!/bin/bash
# ir.sh VER IN.mlir OUT PASS [flags]: dump the IR after PASS.
cd /scratch2/loren/iree-fair/w; V=$1 I=$2 O=$3 P=$4; shift 4
export TMPDIR=$PWD/tmp BANK=4096 ACC=1024 IREELIB=$PWD/cov/v${V}lib IREEC=$PWD/cov/v${V}lib/iree-compile CONV=${CONV-iree-preprocessing-convert-1x1-filter-conv2d-to-matmul}
timeout 55 bash compile_rv.sh $I tmp/x.out --iree-llvmcpu-use-fast-min-max-ops --compile-to=dispatch-creation --mlir-elide-elementsattrs-if-larger=8 --mlir-print-ir-after=$P "$@" 2> $O
grep -c 'IR Dump' $O
