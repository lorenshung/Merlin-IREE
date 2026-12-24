#!/bin/bash
# cmp.sh LIBVER: exact output check, then instructions per dispatch, for every plain convolution.
cd /scratch2/loren/iree-sota-work; /usr/bin/python3 models/plain/gen.py; bash models/plain/run.sh $1 > models/plain/p$1.out 2>&1 || cat models/plain/p$1.out
paste -d' ' models/plain/want.txt <(grep -a '^CHECK' models/plain/p$1.spike | grep -o 'fnv=.*' | cut -c5-) | awk '{print $1, ($2==$3?"ok":"WRONG")}'
grep -aoE 'PERFX,.*' models/plain/p$1.spike | awk -F, '{print $2,$9,$4-$3}' | grep -v slow_memcpy
