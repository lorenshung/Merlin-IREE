#!/bin/bash
# run.sh LIBVER: compile unit.mlir with SmolVLA's flags, run it on Spike, print the check and the per-dispatch cost.
cd /scratch2/loren/iree-sota-work; L=$PWD/cov/v$1lib; T=s$1; U=models/shapes; P=iree-linalg-ext
export TMPDIR=$PWD/tmp BANK=4096 ACC=1024 IREELIB=$L IREEC=$L/iree-compile CONV=iree-preprocessing-convert-1x1-filter-conv2d-to-matmul,$P-convert-attention-to-online-attention,$P-decompose-attention,$P-decompose-aggregated-ops
export PREC="--iree-opt-numeric-precision-reduction=false --iree-llvmcpu-reassociate-fp-reductions=false --iree-llvmcpu-skip-intermediate-roundings=false"
mkdir -p $U/$T.d; bash compile_rv.sh $U/unit.mlir $U/$T.vmfb --iree-llvmcpu-use-fast-min-max-ops --iree-hal-dump-executable-files-to=$U/$T.d > $U/$T.log 2>&1 || { grep -m3 error $U/$T.log; exit 1; }
source env.sh; A=$PWD/models/apps-$T; B=$PWD/models/build-$T
python3 kern/src/gen_app.py $A/model $T module.main 1 0.001 0.001 --vmfb $PWD/$U/$T.vmfb $(for i in $(seq 0 $(($(wc -l < $U/want.txt) - 1))); do echo --ref $PWD/$U/r$i.bin; done) --in $PWD/$U/x.bin:i8:36x36x16 > /dev/null; date > $A/model/payload.stamp
export RISCV_TOOLCHAIN_ROOT=$W/clang RISCV_NEWLIB_SYSROOT=$RV/riscv64-unknown-elf; export PATH=/usr/bin:$PATH
/scratch2/loren/riskybird/backends/chipyard/.conda-env/bin/cmake -G Ninja -S kern/src -B $B -DCMAKE_TOOLCHAIN_FILE=$W/rt/kit/toolchain/riscv_firesim.toolchain.cmake -DCMAKE_BUILD_TYPE=Release -DIREE_SRC=$W/rt/iree-latest/source/Merlin-IREE/third_party/iree_bar -DIREE_RISCV_BARE_METAL_FEATURES=0 -DIREE_HOST_BIN_DIR=$W/rt/iree-latest/prebuilt/bin -DPERFX=ON -DAPP_DIR=$A -DAPPS=model -DHEAP_model=268435456 > $B.log 2>&1 && ninja -C $B -j8 model.elf >> $B.log 2>&1 || { tail -5 $B.log; exit 1; }
LD_LIBRARY_PATH=$RV/lib timeout 100 $RV/bin/spike -m4096 --isa=rv64gc_zicntr --extension=gemmini $B/model.elf > $U/$T.spike 2>&1
grep -aE '^(INVOKE|CHECK)' $U/$T.spike; python3 models/bd.py $U/$T.spike | head -40
