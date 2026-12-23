#!/bin/bash
# submit.sh ELF [TIMEOUT_S]: run a bare-metal ELF on the local U250 (DIM16 FireSimGemminiRocketConfig) via firesim-queue.
set -euo pipefail
W=/scratch2/loren/iree-sota-work
exec env -u HOME -u USER -u LOGNAME -u PATH /usr/local/bin/firesim-queue runworkload-full \
  --chipyard /scratch2/loren/iree-sota-work/fpga/chipyard --workload iree-kernels --bootbinary iree-kernels.elf \
  --stage-from "$(readlink -f "$1")" --timeout "${2:-1800}" --project iree-sota \
  --hw-config alveo_u250_firesim_gemmini_rocket_30mhz --hwdb-config-artifact $W/fpga/hwdb.yaml --background
