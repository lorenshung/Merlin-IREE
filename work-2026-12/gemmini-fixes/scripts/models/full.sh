#!/bin/bash
# full.sh TAG VMFB REF PERFX IN...: link a model VMFB with its inputs and reference into models/elf/TAG.elf.
set -euo pipefail
source /scratch2/loren/iree-sota-work/env.sh; export TMPDIR=$W/tmp; T=$1; V=$(readlink -f $2); REF=$(readlink -f $3); PX=$4; shift 4
A=$W/models/apps-$T; B=$W/models/build-$T; mkdir -p $W/models/elf; I=(); for x in "$@"; do I+=(--in "$x"); done
python3 $W/kern/src/gen_app.py $A/model $T module.main 1 0.001 0.001 --vmfb $V --ref $REF "${I[@]}"
date > $A/model/payload.stamp
export RISCV_TOOLCHAIN_ROOT=$W/clang RISCV_NEWLIB_SYSROOT=$RV/riscv64-unknown-elf
/scratch2/loren/riskybird/backends/chipyard/.conda-env/bin/cmake -G Ninja -S $W/kern/src -B $B -DCMAKE_TOOLCHAIN_FILE=$W/rt/kit/toolchain/riscv_firesim.toolchain.cmake -DCMAKE_BUILD_TYPE=Release \
 -DIREE_SRC=$W/rt/iree-latest/source/Merlin-IREE/third_party/iree_bar -DIREE_RISCV_BARE_METAL_FEATURES=0 -DIREE_HOST_BIN_DIR=$W/rt/iree-latest/prebuilt/bin \
 -DPERFX=$PX -DAPP_DIR=$A -DAPPS=model -DHEAP_model=${HEAP:-1610612736} > $B.cmake.log 2>&1 || { tail -20 $B.cmake.log; exit 1; }
nice -n 10 ninja -C $B -j8 model.elf > $B.ninja.log 2>&1 || { tail -30 $B.ninja.log; exit 1; }
mv $B/model.elf $W/models/elf/$T.elf; ls -la $W/models/elf/$T.elf
