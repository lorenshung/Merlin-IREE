#!/bin/bash
# kc.sh VER SUITE TAG [flags]: compile kern/SUITE/kernels.mlir with cov/vVERlib to kern/TAG.vmfb.
cd /scratch2/loren/iree-fair/w; V=$1 S=$2 T=$3; shift 3
export TMPDIR=$PWD/tmp BANK=4096 ACC=1024 IREELIB=$PWD/cov/v${V}lib IREEC=$PWD/cov/v${V}lib/iree-compile
export CONV=iree-preprocessing-convert-1x1-filter-conv2d-to-matmul,iree-linalg-ext-convert-attention-to-online-attention,iree-linalg-ext-decompose-attention,iree-linalg-ext-decompose-aggregated-ops
rm -rf kern/$T.d; mkdir -p kern/$T.d
bash compile_rv.sh kern/$S/kernels.mlir kern/$T.vmfb --iree-llvmcpu-use-fast-min-max-ops --iree-hal-dump-executable-files-to=kern/$T.d "$@" > kern/$T.log 2>&1; r=$?
echo "$T rc $r $(grep -m2 -oE 'error: .*' kern/$T.log | cut -c1-200)"
