#!/bin/bash
# cmp.sh LIBVER: exact output check, then instructions per dispatch, for every ReLU spelling.
cd /scratch2/loren/iree-sota-work; /usr/bin/python3 models/relu/gen.py; bash models/relu/run.sh $1 > models/relu/r$1.out 2>&1 || cat models/relu/r$1.out
paste -d' ' models/relu/want.txt <(grep -a '^CHECK' models/relu/r$1.spike | grep -o 'fnv=.*' | cut -c5-) | awk '{print $1, ($2==$3?"ok":"WRONG")}'
grep -aoE 'PERFX,.*' models/relu/r$1.spike | awk -F, '{print $2,$9,$4-$3}' | grep -v slow_memcpy
