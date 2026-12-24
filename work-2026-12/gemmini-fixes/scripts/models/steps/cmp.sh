#!/bin/bash
# cmp.sh LIBVER: exact output check, then instructions per dispatch, for every int8 step.
cd /scratch2/loren/iree-sota-work; /usr/bin/python3 models/steps/gen.py; bash models/steps/run.sh $1 > models/steps/st$1.out 2>&1 || cat models/steps/st$1.out
paste -d' ' models/steps/want.txt <(grep -a '^CHECK' models/steps/st$1.spike | grep -o 'fnv=.*' | cut -c5-) | awk '{print $1, ($2==$3?"ok":"WRONG")}'
grep -aoE 'PERFX,.*' models/steps/st$1.spike | awk -F, '{print $2,$9,$4-$3}' | grep -v slow_memcpy
