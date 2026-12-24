// RUN: rm -rf %t
// RUN: iree-opt %s --iree-plugin=gemmini -o /dev/null \
// RUN:   --pass-pipeline='builtin.module(hal.executable(iree-hal-serialize-target-executables{target=llvm-cpu dump-intermediates-path=%t}))'
// RUN: FileCheck %s < %t/module_gemmini_riscv.codegen.ll

// Drive the gemmini.intr.* -> llvm.intr.riscv.* translation via the
// auto-generated GemminiConversions.inc. The Gemmini compiler plugin registers
// the translation, and llvm-cpu serialization dumps the LLVM IR it produces.

hal.executable @gemmini {
  hal.executable.variant @riscv target(<"llvm-cpu", "embedded-elf-riscv_64", {cpu = "generic", target_triple = "riscv64-unknown-unknown-eabi-elf"}>) {
    builtin.module {
      llvm.func @flush_intrinsic(%rs1: i64, %rs2: i64) {
        // CHECK: call void @llvm.riscv.flush(i64
        gemmini.intr.flush %rs1, %rs2
        llvm.return
      }

      llvm.func @mvin_intrinsic(%rs1: i64, %rs2: i64) {
        // CHECK: call void @llvm.riscv.mvin(i64
        gemmini.intr.mvin %rs1, %rs2
        llvm.return
      }

      llvm.func @config_ex_intrinsic(%rs1: i64, %rs2: i64) {
        // CHECK: call void @llvm.riscv.config(i64
        gemmini.intr.config %rs1, %rs2
        llvm.return
      }
    }
  }
}
