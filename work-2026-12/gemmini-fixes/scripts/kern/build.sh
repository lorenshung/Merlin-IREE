#!/bin/bash
# build.sh TAG CASEDIR VMFB [plain|trace] [NWARM]: link CASEDIR/cases.h and VMFB into kern/elf/TAG.elf
set -euo pipefail
source /scratch2/loren/iree-sota-work/env.sh
TAG=$1; CASES=$2; VMFB=$(readlink -f "$3"); V=${4:-plain}; NW=${5:-5}
A=$W/kern/apps-$TAG/kernels; mkdir -p $A $W/kern/elf
{ echo "#define NWARM $NW"; cat $W/kern/src/runner_kernels.c; } > $A/runner.c; cp $CASES/cases.h $A/
cat > $A/embed.S <<S
.section .vmfb_data,"a",@progbits
.balign 64
.global kernels_vmfb_start
kernels_vmfb_start:
.incbin "$VMFB"
.global kernels_vmfb_end
kernels_vmfb_end:
S
date > $A/payload.stamp
export RISCV_TOOLCHAIN_ROOT=$W/clang RISCV_NEWLIB_SYSROOT=$RV/riscv64-unknown-elf
PX=OFF; [ $V = trace ] && PX=ON
B=$W/kern/build-$TAG
CM=/scratch2/loren/riskybird/backends/chipyard/.conda-env/bin/cmake
$CM -G Ninja -S $W/kern/src -B $B -DCMAKE_TOOLCHAIN_FILE=$W/rt/kit/toolchain/riscv_firesim.toolchain.cmake -DCMAKE_BUILD_TYPE=Release \
  -DIREE_SRC=$W/rt/iree-latest/source/Merlin-IREE/third_party/iree_bar -DIREE_RISCV_BARE_METAL_FEATURES=0 \
  -DIREE_HOST_BIN_DIR=$W/rt/iree-latest/prebuilt/bin -DPERFX=$PX -DAPP_DIR=$W/kern/apps-$TAG -DAPPS=kernels -DHEAP_kernels=1610612736 > $B.cmake.log 2>&1 || { tail -30 $B.cmake.log; exit 1; }
nice -n 10 ninja -C $B -j16 kernels.elf > $B.ninja.log 2>&1 || { tail -40 $B.ninja.log; exit 1; }
cp $B/kernels.elf $W/kern/elf/$TAG.elf; sha256sum $W/kern/elf/$TAG.elf
