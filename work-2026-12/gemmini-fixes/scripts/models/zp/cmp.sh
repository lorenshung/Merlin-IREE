#!/bin/bash
# cmp.sh LIBVER: exact output check, then instructions per dispatch, for every zero point case.
cd /scratch2/loren/iree-sota-work; /usr/bin/python3 models/zp/gen.py; bash models/zp/run.sh $1 > models/zp/z$1.out 2>&1 || cat models/zp/z$1.out
paste -d' ' models/zp/want.txt <(grep -a '^CHECK' models/zp/z$1.spike | grep -o 'fnv=.*' | cut -c5-) | awk '{print $1, ($2==$3?"ok":"WRONG")}'
grep -aoE 'PERFX,.*' models/zp/z$1.spike | awk -F, '{print $2,$9,$4-$3}' | grep -v slow_memcpy
