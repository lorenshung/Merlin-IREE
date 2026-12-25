#!/bin/bash
# sweep.sh TAG VER NVAR SHAPE...: generate, compile, link and submit a tile sweep.
cd /scratch2/loren/iree-fair/w; T=$1 V=$2 N=$3; shift 3
/scratch2/loren/tools-venv/bin/python3 kern/sweep.py kern/sw-$T $N "$@" || exit 1
c() { mkdir -p kern/sw-$1$3; cp kern/sw-$1/t$3.mlir kern/sw-$1$3/kernels.mlir; MERLIN_GEMMINI_TILE_OVERRIDE=$(cat kern/sw-$1/t$3.ovr) ./kc.sh $2 sw-$1$3 sw-$1$3; }; export -f c
seq 0 $((N-1)) | xargs -P 6 -I{} bash -c "c $T $V {}"
F=; for i in $(seq 0 $((N-1))); do F="$F $PWD/kern/sw-$T$i.vmfb"; done
bash kern/buildm.sh sw$T $PWD/kern/sw-$T "$F" plain ${NW:-2} | tail -1 && bash fpga/submit.sh $PWD/kern/elf/sw$T.elf ${TMO:-900} 2>&1 | tail -1; firesim-queue status | tail -3
