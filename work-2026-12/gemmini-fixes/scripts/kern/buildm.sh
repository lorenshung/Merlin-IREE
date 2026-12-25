#!/bin/bash
# buildm.sh TAG CASEDIR "VMFB..." [plain|trace] [NWARM]: link CASEDIR/cases.h and VMFB into kern/elf/TAG.elf
set -euo pipefail
source /scratch2/loren/iree-fair/w/env.sh
TAG=$1; CASES=$2; VMFBS=$3; V=${4:-plain}; NW=${5:-5}
A=$W/kern/apps-$TAG/kernels; mkdir -p $A $W/kern/elf
{ echo "#define NWARM $NW"; [ -z "${SHIFT:-}" ] || echo "#define SHIFT $SHIFT"; cat $W/kern/src/runner_multi.c; } > $A/runner.c; cp $CASES/cases.h $A/
echo '.section .vmfb_data,"a",@progbits' > $A/embed.S; : > $A/vmfbs.h; rm -f $A/cmod*.c; T=; C=; n=0; m=0
for f in $VMFBS; do f=$(readlink -f $f)
  if [[ $f = *.c ]]; then
    { echo "#define module_create cmod${m}_create"; echo '#define EMITC_IMPLEMENTATION'; cat $f; } > $A/cmod$m.c
    echo "iree_status_t cmod${m}_create(iree_vm_instance_t*, iree_allocator_t, iree_vm_module_t**);" >> $A/vmfbs.h; C="$C cmod${m}_create,"; m=$((m+1))
  else
    printf '.balign 64\n.global vmfb%d_start\nvmfb%d_start:\n.incbin "%s"\n.global vmfb%d_end\nvmfb%d_end:\n' $n $n "$f" $n $n >> $A/embed.S
    echo "extern const uint8_t vmfb${n}_start[], vmfb${n}_end[];" >> $A/vmfbs.h; T="$T{vmfb${n}_start, vmfb${n}_end}, "; n=$((n+1))
  fi; done
[ -n "$T" ] || T='{0, 0}'
echo "static const vmfb_t VMFBS[] = {$T}; static const cmodule_t CMODS[] = {${C:-0}}; enum { NVMFBS = $n, NCMODS = $m };" >> $A/vmfbs.h
date > $A/payload.stamp
export RISCV_TOOLCHAIN_ROOT=$W/clang RISCV_NEWLIB_SYSROOT=$RV/riscv64-unknown-elf
PX=OFF; [ $V = trace ] && PX=ON
B=$W/kern/build-$TAG
CM=/scratch2/loren/riskybird/backends/chipyard/.conda-env/bin/cmake
$CM -G Ninja -S $W/kern/src -B $B -DCMAKE_TOOLCHAIN_FILE=$W/rt/kit/toolchain/riscv_firesim.toolchain.cmake -DCMAKE_BUILD_TYPE=Release \
  -DIREE_SRC=$W/rt/iree-latest/source/Merlin-IREE/third_party/iree_bar -DIREE_RISCV_BARE_METAL_FEATURES=0 \
  -DIREE_HOST_BIN_DIR=$W/rt/iree-latest/prebuilt/bin -DPERFX=$PX -DINLINE_HAL=${INLINE:-OFF} -DAPP_DIR=$W/kern/apps-$TAG -DAPPS=kernels -DHEAP_kernels=1610612736 > $B.cmake.log 2>&1 || { tail -30 $B.cmake.log; exit 1; }
nice -n 10 ninja -C $B -j16 kernels.elf > $B.ninja.log 2>&1 || { tail -40 $B.ninja.log; exit 1; }
cp $B/kernels.elf $W/kern/elf/$TAG.elf; sha256sum $W/kern/elf/$TAG.elf
