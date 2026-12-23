#!/bin/bash
# build.sh TAG VMFB [plain|trace] [NINV]: link the ResNet VMFB with its input and ORT reference into models/elf/TAG.elf
set -euo pipefail
source /scratch2/loren/iree-sota-work/env.sh; T=$1; V=$(readlink -f $2); PX=OFF; [ "${3:-plain}" = trace ] && PX=ON
A=$W/models/apps-$T; B=$W/models/build-$T; mkdir -p $W/models/elf
python3 $W/kern/src/gen_app.py $A/resnet resnet50 "${ENTRY:-module.main_graph}" ${4:-1} 0.6 0.0 --vmfb $V --in $W/models/rn_input.f32:f32:1x3x224x224 --ref $W/models/rn_golden.f32
date > $A/resnet/payload.stamp
export RISCV_TOOLCHAIN_ROOT=$W/clang RISCV_NEWLIB_SYSROOT=$RV/riscv64-unknown-elf
/scratch2/loren/riskybird/backends/chipyard/.conda-env/bin/cmake -G Ninja -S $W/kern/src -B $B -DCMAKE_TOOLCHAIN_FILE=$W/rt/kit/toolchain/riscv_firesim.toolchain.cmake -DCMAKE_BUILD_TYPE=Release \
 -DIREE_SRC=$W/rt/iree-latest/source/Merlin-IREE/third_party/iree_bar -DIREE_RISCV_BARE_METAL_FEATURES=0 -DIREE_HOST_BIN_DIR=$W/rt/iree-latest/prebuilt/bin \
 -DPERFX=$PX -DAPP_DIR=$A -DAPPS=resnet -DHEAP_resnet=1610612736 > $B.cmake.log 2>&1 || { tail -20 $B.cmake.log; exit 1; }
nice -n 10 ninja -C $B -j16 resnet.elf > $B.ninja.log 2>&1 || { tail -30 $B.ninja.log; exit 1; }
cp $B/resnet.elf $W/models/elf/$T.elf; ls -la $W/models/elf/$T.elf
