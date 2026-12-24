#!/bin/bash
# after.sh VER: lit tests, all kernel suites, ResNet both ways, TinyLlama and Merlin's 57 programs with cov/vVERlib, all at once.
cd /scratch2/loren/iree-fair/w; V=$1; R=--iree-gemmini-round-residual-operands; L=$PWD/cov/v${V}lib
./lit2.sh $V > tmp/a-lit 2>&1 &
./kc.sh $V suite-ab ab$V > tmp/a-ab 2>&1 & ./kc.sh $V canon0 cn$V > tmp/a-cn 2>&1 &
./kc.sh $V suite-ops op$V > tmp/a-op 2>&1 &
./kc.sh $V suite-fair fair$V $R > tmp/a-fair 2>&1 &
bash models/c.sh resnet $V rnx$V > tmp/a-rnx 2>&1 & EXTRA=$R bash models/c.sh resnet $V rnr$V > tmp/a-rnr 2>&1 &
bash models/c.sh tiny $V tiny$V > tmp/a-tiny 2>&1 &
FLAGS=--iree-llvmcpu-use-fast-min-max-ops BANK=4096 ACC=1024 CONV=iree-preprocessing-convert-1x1-filter-conv2d-to-matmul cov/own.sh $L $L v$V suite-own57 > tmp/a-own 2>&1 &
wait; cat tmp/a-*
