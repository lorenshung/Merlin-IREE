#!/bin/bash
# cmp.sh LIBVER: exact output check, then instructions per dispatch, for every zero point case.
cd /scratch2/loren/iree-sota-work; /usr/bin/python3 models/sums/gen.py; bash models/sums/run.sh $1 > models/sums/su$1.out 2>&1 || cat models/sums/su$1.out
paste -d' ' models/sums/want.txt <(grep -a '^CHECK' models/sums/su$1.spike | grep -o 'fnv=.*' | cut -c5-) | awk '{print $1, ($2==$3?"ok":"WRONG")}'
grep -aoE 'PERFX,.*' models/sums/su$1.spike | awk -F, '{print $2,$9,$4-$3}' | grep -v slow_memcpy
