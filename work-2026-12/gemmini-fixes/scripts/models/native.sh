#!/bin/bash
# native.sh TAG: compile ResNet with native Gemmini convolutions (4096/1024) and summarise dispatches or errors.
cd /scratch2/loren/iree-sota-work; T=$1; shift; rm -rf models/rn_$T.d; mkdir -p models/rn_$T.d
CONV=iree-preprocessing-convert-1x1-filter-conv2d-to-matmul BANK=4096 ACC=1024 ./compile_rv.sh models/rn.mlir models/rn_$T.vmfb --iree-llvmcpu-use-fast-min-max-ops --iree-hal-dump-executable-files-to=models/rn_$T.d "$@" > models/rn_$T.compile.log 2>&1
echo "rc $?"; grep -oE '(dispatch_[0-9]+\.mlir:[0-9:]+ )?error: .*' models/rn_$T.compile.log | grep -v 'failed to run translation' | cut -c1-200 | head -8
grep -hoE 'func.func @[^ (]*dispatch_[0-9]+_[A-Za-z0-9_]+' models/rn_$T.d/configured_module_main* | sed 's/.*dispatch_[0-9]*_//' | sort | uniq -c | sort -rn
