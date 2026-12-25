#!/bin/bash
# compile_rv.sh IN OUT [extra flags]. October kprofC flag set; IREEC, BANK, ACC overridable.
set -euo pipefail
source /scratch2/loren/iree-sota-work/env.sh
IN=$1; OUT=$2; shift 2
PREC=${PREC---iree-opt-numeric-precision-reduction=false --iree-llvmcpu-reassociate-fp-reductions=false --iree-llvmcpu-skip-intermediate-roundings=false --iree-input-demote-f64-to-f32=false}
IREEC=${IREEC:-$W/cbuild/tools/iree-compile}
[ "$IREEC" = "$W/cbuild/tools/iree-compile" ] && export LD_LIBRARY_PATH=$W/cbuild/lib
[ -n "${IREELIB:-}" ] && export LD_LIBRARY_PATH=$IREELIB  # env.sh points at October's library
exec nice -n 10 "$IREEC" "$IN" \
  --iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-execution-model=${EXEC:-async-internal} \
  --iree-opt-data-tiling=false --iree-dispatch-creation-data-tiling=false \
  --iree-llvmcpu-enable-ukernels=none --iree-llvmcpu-link-ukernel-bitcode=false --iree-llvmcpu-number-of-threads=8 \
  $PREC \
  --iree-llvmcpu-target-triple=riscv64-unknown-elf --iree-llvmcpu-target-abi=lp64d \
  --iree-llvmcpu-target-cpu-features=+m,+a,+f,+d,+c --iree-llvmcpu-target-vector-width-in-bytes=8 --iree-llvmcpu-link-embedded=true \
  --iree-plugin=gemmini --iree-gemmini-enable --iree-gemmini-lower-back-to-iree=false --iree-gemmini-use-loop-ws=true --iree-gemmini-mx-format=disabled \
  --iree-gemmini-dim=16 --iree-gemmini-addr-len=32 --iree-gemmini-bank-num=4 --iree-gemmini-bank-rows=${BANK:-2048} --iree-gemmini-acc-rows=${ACC:-512} --iree-gemmini-elem-bits=8 --iree-gemmini-acc-bits=32 \
  "--iree-preprocessing-pass-pipeline=builtin.module(util.func(iree-preprocessing-convert-conv-to-channels-last),util.func(iree-global-opt-quantized-conv-to-conv),util.func(${CONV:-iree-global-opt-convert-conv2d-to-img2col}))" \
  "$@" -o "$OUT"
