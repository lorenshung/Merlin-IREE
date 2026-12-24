#!/bin/bash
# compile.sh MODEL LIBVER TAG: compile resnet | tiny | smol with cov/vLIBVERlib to models/full/TAG.vmfb. ATTN=1 (default) splits attention early.
cd /scratch2/loren/iree-fair/w; M=$1 L=$PWD/cov/v$2lib T=$3; C1=iree-preprocessing-convert-1x1-filter-conv2d-to-matmul
[ "${ATTN:-1}" = 1 ] && C1=$C1,iree-linalg-ext-convert-attention-to-online-attention,iree-linalg-ext-decompose-attention,iree-linalg-ext-decompose-aggregated-ops
export TMPDIR=$PWD/tmp BANK=4096 ACC=1024 CONV=$C1 IREELIB=$L IREEC=$L/iree-compile; X=""
case $M in
resnet) IN=models/rn.mlir ;;
tiny) IN=models/export/tinyllama/int8/model.mlir; X=--iree-opt-const-eval=false ;;
smol) IN=models/export/smolvla/october/smolVLA.q.int8.mlir; export PREC="--iree-opt-numeric-precision-reduction=false --iree-llvmcpu-reassociate-fp-reductions=false --iree-llvmcpu-skip-intermediate-roundings=false" ;;
esac
rm -rf models/full/$T.d; mkdir -p models/full/$T.d
systemd-run --user --scope -q -p MemoryMax=24G bash compile_rv.sh $IN models/full/$T.vmfb --iree-llvmcpu-use-fast-min-max-ops $X ${EXTRA:-} --iree-hal-dump-executable-files-to=models/full/$T.d > models/full/$T.log 2>&1
echo "$T rc $? $(ls -la models/full/$T.vmfb 2>/dev/null | cut -d' ' -f5)"; grep -m3 -oE 'error: .*' models/full/$T.log | cut -c1-200
