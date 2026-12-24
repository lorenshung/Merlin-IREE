#!/bin/bash
# mk.sh VER: rebuild the compiler from the working tree and keep it as cov/vVERlib.
F=/scratch2/loren/iree-fair; D=$F/w/cov/v$1lib; unset LD_LIBRARY_PATH
systemd-run --user --scope -q -p MemoryMax=80G nice -n 15 /usr/bin/ninja -C $F/build -j24 iree-compile iree-opt > $F/mk-$1.log 2>&1 || { grep -E -A6 'error:|FAILED' $F/mk-$1.log | head -50; exit 1; }
rm -rf $D; mkdir -p $D; cp $F/build/tools/iree-compile $F/build/tools/iree-opt $D/; cp -a $F/build/lib/libIREECompiler.so* $D/ 2>/dev/null; ls $D
