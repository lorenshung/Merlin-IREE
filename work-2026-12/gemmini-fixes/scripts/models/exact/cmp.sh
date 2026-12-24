#!/bin/bash
# cmp.sh LIBVER: exact output check, then instructions per dispatch, for every zero point case.
cd /scratch2/loren/iree-sota-work; /usr/bin/python3 models/exact/gen.py; bash models/exact/run.sh $1 > models/exact/ex$1.out 2>&1 || cat models/exact/ex$1.out
paste -d' ' models/exact/want.txt <(grep -a '^CHECK' models/exact/ex$1.spike | grep -o 'fnv=.*' | cut -c5-) | awk '{print $1, ($2==$3?"ok":"WRONG")}'
grep -aoE 'PERFX,.*' models/exact/ex$1.spike | awk -F, '{print $2,$9,$4-$3}' | grep -v slow_memcpy
