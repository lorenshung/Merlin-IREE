//===- LegalizeForLLVMExport.cpp - Prepare Gemmini for LLVM translation ---===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Original File sourced and modified from
// https://github.com/buddy-compiler/buddy-mlir
//
//===----------------------------------------------------------------------===//

#include <cmath>
#include <cstdlib>

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include "compiler/src/merlin/Dialect/Gemmini/IR/GemminiDialect.h"
#include "compiler/src/merlin/Dialect/Gemmini/IR/GemminiOps.h"
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ConvLoop.h"
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Int8Table.h"
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Passes.h"
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Transforms.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "mlir/Support/LLVM.h"
#include "third_party/iree_bar/runtime/src/iree/hal/local/loaders/merlin_debug_addresses.h"

using namespace mlir;
using namespace mlir::iree_compiler::Gemmini;

namespace {

int64_t getNumberFromValue(Value &value) {
	return dyn_cast<IntegerAttr>(value.getDefiningOp()->getAttr("value"))
		.getInt();
}

acc_scale_t_bits acc_scale_t_to_acc_scale_t_bits(acc_scale_t x) {
	union {
		acc_scale_t_bits b;
		acc_scale_t f;
	} un;

	un.f = x;
	return un.b;
}

scale_t_bits scale_t_to_scale_t_bits(scale_t x) {
	union {
		scale_t_bits b;
		scale_t f;
	} un;

	un.f = x;
	return un.b;
}

// This function is used to insert a fence operation to ensure that the
// NPU and CPU memory operations are executed in the correct order.
//
// LLVM's seq_cst FenceOp lowers to `fence rw, rw` on RISC-V. Gemmini's DMA
// participates in the I/O predecessor/successor sets, and the canonical
// libgemmini synchronization primitive is the unqualified `fence` instruction
// (`fence iorw, iorw`). The narrower LLVM fence allowed a CPU epilogue in the
// same dispatch to read an MVOUT destination before Gemmini completed it.
constexpr double kLoadRequestCycles = 7, kStoreRequestCycles = 10,
				 kPartialRowCycles = 2, kTileStartCycles = 250;

void insertFence(Location loc, OpBuilder &rewriter) {
	auto asmDialect = LLVM::AsmDialectAttr::get(
		rewriter.getContext(), LLVM::AsmDialect::AD_ATT);
	LLVM::InlineAsmOp::create(rewriter, loc,
		/*resultTypes=*/TypeRange(), /*operands=*/ValueRange(),
		/*asm_string=*/"fence", /*constraints=*/"",
		/*has_side_effects=*/true, /*is_align_stack=*/false,
		LLVM::TailCallKind::None, asmDialect,
		/*operand_attrs=*/ArrayAttr());
}

template <typename IntrOp = MvinIntrOp>
void gemminiMvinOffset(const Value &mem, const size_t offset,
	const uint32_t SpAddr, const size_t cols, const size_t rows,
	int64_t addrLen, ConversionPatternRewriter &rewriter) {
	Location loc = mem.getLoc();
	Value offsetOp = rewriter.create<arith::ConstantOp>(
		loc, rewriter.getI64IntegerAttr(offset));
	IntegerType i64Type = rewriter.getI64Type();
	Value configPtr =
		rewriter.create<arith::AddIOp>(loc, i64Type, mem, offsetOp);
	uint64_t spadAddrInt = (uint64_t)rows << (addrLen + 16) |
		(uint64_t)cols << addrLen | (uint64_t)SpAddr;
	Value spad = rewriter.create<arith::ConstantOp>(
		loc, rewriter.getI64IntegerAttr(spadAddrInt));
	rewriter.create<IntrOp>(loc, configPtr, spad);
}

void gemminiMvoutOffset(const Value &mem, const size_t offset,
	const uint32_t SpAddr, const size_t cols, const size_t rows,
	int64_t addrLen, ConversionPatternRewriter &rewriter) {
	Location loc = mem.getLoc();
	Value offsetOp = rewriter.create<arith::ConstantOp>(
		loc, rewriter.getI64IntegerAttr(offset));
	IntegerType i64Type = rewriter.getI64Type();
	Value configPtr =
		rewriter.create<arith::AddIOp>(loc, i64Type, mem, offsetOp);
	uint64_t spadAddrInt = (uint64_t)rows << (addrLen + 16) |
		(uint64_t)cols << addrLen | (uint64_t)SpAddr;
	Value spad = rewriter.create<arith::ConstantOp>(
		loc, rewriter.getI64IntegerAttr(spadAddrInt));
	rewriter.create<MvoutIntrOp>(loc, configPtr, spad);
}

} // namespace

template <typename OpTy>
class ForwardOperands : public OpConversionPattern<OpTy> {
	using OpConversionPattern<OpTy>::OpConversionPattern;

	LogicalResult matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
		ConversionPatternRewriter &rewriter) const final {
		if (adaptor.getOperands().getTypes() == op->getOperands().getTypes())
			return rewriter.notifyMatchFailure(
				op, "operand types already match");
		rewriter.modifyOpInPlace(
			op, [&]() { op->setOperands(adaptor.getOperands()); });
		return success();
	}
};

class ReturnOpTypeConversion : public OpConversionPattern<func::ReturnOp> {
  public:
	using OpConversionPattern<func::ReturnOp>::OpConversionPattern;

	LogicalResult matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const final {
		rewriter.modifyOpInPlace(
			op, [&]() { op->setOperands(adaptor.getOperands()); });
		return success();
	}
};

struct GemminiFlushLowering : public ConvertOpToLLVMPattern<FlushOp> {
	using ConvertOpToLLVMPattern<FlushOp>::ConvertOpToLLVMPattern;
	LogicalResult matchAndRewrite(FlushOp flushOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = flushOp.getLoc();
		Value skip = flushOp.getSkip();
		IntegerAttr rs2Attr = rewriter.getI64IntegerAttr(0);
		Value rs2 = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64Type(), rs2Attr);
		rewriter.replaceOpWithNewOp<FlushIntrOp>(flushOp, skip, rs2);
		return success();
	}
};

struct GemminiConfigStLowering : public ConvertOpToLLVMPattern<ConfigStOp> {
	using ConvertOpToLLVMPattern<ConfigStOp>::ConvertOpToLLVMPattern;
	LogicalResult matchAndRewrite(ConfigStOp configStOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Value strideValue = configStOp.getStride();
		int stride = getNumberFromValue(strideValue);
		float scale = configStOp.getScale().convertToFloat();
		Location loc = configStOp.getLoc();
		uint64_t rs1 = ((uint64_t)configStOp.getActivation() << 2) | CONFIG_ST;
		uint64_t arg =
			(uint64_t)acc_scale_t_to_acc_scale_t_bits((acc_scale_t)scale)
				<< 32 |
			(uint32_t)stride;
		Value value1 = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs1));
		Value value2 = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(arg));
		rewriter.replaceOpWithNewOp<ConfigIntrOp>(configStOp, value1, value2);
		return success();
	}
};

struct GemminiConfigLdLowering : public ConvertOpToLLVMPattern<ConfigLdOp> {
	using ConvertOpToLLVMPattern<ConfigLdOp>::ConvertOpToLLVMPattern;
	explicit GemminiConfigLdLowering(
		LLVMTypeConverter &typeConverter, int64_t dim)
		: ConvertOpToLLVMPattern(typeConverter), dim(dim) {}
	LogicalResult matchAndRewrite(ConfigLdOp configLdOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Value rs2Value = configLdOp.getStride();
		float scale = configLdOp.getScale().convertToFloat();
		uint64_t blockMvinStride = configLdOp.getBlockMvinStride();
		if (blockMvinStride == (uint64_t)-1)
			blockMvinStride = dim;
		uint64_t pixelRepeats = configLdOp.getPixelRepeats();
		uint64_t rs1 = (uint64_t)scale_t_to_scale_t_bits(scale) << 32 |
			(blockMvinStride << 16) | pixelRepeats << 8 |
			configLdOp.getId() << 3 | configLdOp.getShrunk() << 2 | CONFIG_LD;
		Location loc = configLdOp.getLoc();
		Value rs1value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs1));
		rewriter.replaceOpWithNewOp<ConfigIntrOp>(
			configLdOp, rs1value, rs2Value);
		return success();
	}

  private:
	int64_t dim;
};

struct GemminiConfigExLowering : public ConvertOpToLLVMPattern<ConfigExOp> {
	GemminiConfigExLowering(LLVMTypeConverter &converter, int64_t mxFormat)
		: ConvertOpToLLVMPattern<ConfigExOp>(converter), mxFormat(mxFormat) {}

	LogicalResult matchAndRewrite(ConfigExOp configExOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		IntegerType i64Type = rewriter.getI64Type();
		Location loc = configExOp.getLoc();
		float scale = configExOp.getSysAccScale().convertToFloat();
		// mxGemmini CONFIG_EX bits (gemmini.h:269-284,
		// MxParameters.scala:124-130). When mxFormat==-1 (Disabled) all
		// MX bits are zero — vanilla-Gemmini behavior preserved
		// byte-identically.
		uint64_t mxBits = 0;
		if (mxFormat >= 0) {
			// 2026-05-08: empirically derived from matmul_tiled_fp8.c
			// (gemmini-mx@69a1c038, software/gemmini-rocc-tests/bareMetalC),
			// which is the only working FP8 matmul reference and does PASS
			// on RadianceGemminiOnlyConfig in 17 s wallclock. Its CONFIG_EX
			// is `gemmini_extended3_config_ex(WS, 0, 0, ACC_SCALE_IDENTITY,
			// 1, 1, 0, 0, false, 0, 0, 3, 0)` — i.e.
			// act_mx_fmt=0, wgt_mx_fmt=0, out_mx_fmt=3, uselut=0.
			// Despite both inputs being 8-bit FP8 (e4m3) data, the
			// hardware expects act=wgt=0 (the "8-bit-input" PE-mode keyed
			// by code=0 in MxFormats.scala when the spatial array runs
			// in narrow_type=true mode driven by the input width 8). The
			// out_mx_fmt=3 selects the BF16 dequant output mode used by
			// the requantizer's mvout path. matmul_ws_mx_generic.c uses
			// (1,1,1,1) for FP6 and (1) here would also be valid, but
			// (0,0,3,0) is the path the upstream FP8 test exercises.
			//
			// Bundle layout per gemmini.h's gemmini_extended3_config_ex
			// macro comment + GemminiISA.scala::ConfigExRs1 (LSB→MSB):
			//   [1:0] cmd_type, [2] dataflow, [4:3] activation,
			//   [5] uselut, [6] _spacer0, [7] set_only_strides,
			//   [8] a_transpose, [9] b_transpose,
			//   [11:10] act_mx_fmt, [13:12] wgt_mx_fmt,
			//   [15:14] out_mx_fmt.
			//
			// We treat any non-Disabled mxFormat as "FP8 mode" for now;
			// FP6 / FP4 would need different (act,wgt,out,uselut) tuples
			// + the LUT load/CONFIG_SCALE_MEM scaffolding from
			// matmul_ws_mx_generic.c.
			const uint64_t actMxFmt = 0;
			const uint64_t wgtMxFmt = 0;
			const uint64_t outMxFmt = 3;
			mxBits = (actMxFmt << 10) | (wgtMxFmt << 12) | (outMxFmt << 14);
		}
		uint64_t rs1 = (uint64_t)acc_scale_t_to_acc_scale_t_bits(scale) << 32 |
			configExOp.getAStride() << 16 | mxBits |
			configExOp.getBTranspose() << 9 | configExOp.getATranspose() << 8 |
			configExOp.getSetOnlyStrides() << 7 | configExOp.getSysAct() << 3 |
			configExOp.getDataflow() << 2 | CONFIG_EX;

		uint64_t rs2 = configExOp.getCStride() << 48 | configExOp.getSysShift();
		IntegerAttr rs1Attr = rewriter.getI64IntegerAttr(rs1);
		IntegerAttr rs2Attr = rewriter.getI64IntegerAttr(rs2);
		Value rs1Value =
			rewriter.create<arith::ConstantOp>(loc, i64Type, rs1Attr);
		Value rs2Value =
			rewriter.create<arith::ConstantOp>(loc, i64Type, rs2Attr);
		rewriter.replaceOpWithNewOp<ConfigIntrOp>(
			configExOp, rs1Value, rs2Value);
		return success();
	}

  private:
	int64_t mxFormat;
};

struct GemminiConfigNormLowering : public ConvertOpToLLVMPattern<ConfigNormOp> {
	using ConvertOpToLLVMPattern<ConfigNormOp>::ConvertOpToLLVMPattern;
	LogicalResult matchAndRewrite(ConfigNormOp configNormOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = configNormOp.getLoc();
		uint64_t rs1 =
			(((uint64_t)((uint32_t)configNormOp.getQConst())) << 32) |
			(configNormOp.getQConstType() & 1) << 18 |
			(configNormOp.getSetStatsIdOnly() & 1) << 17 |
			(configNormOp.getActMsb() & 1) << 16 |
			configNormOp.getStatsId() << 8 | CONFIG_BERT;
		uint64_t rs2 =
			(((uint64_t)((uint32_t)configNormOp.getIgeluQc())) << 32) |
			((uint64_t)((uint32_t)configNormOp.getIgeluQb()));
		Value rs1Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs1));
		Value rs2Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs2));
		rewriter.replaceOpWithNewOp<ConfigIntrOp>(
			configNormOp, rs1Value, rs2Value);
		return success();
	}
};

struct GemminiMvinLowering : public ConvertOpToLLVMPattern<MvinOp> {
	using ConvertOpToLLVMPattern<MvinOp>::ConvertOpToLLVMPattern;
	explicit GemminiMvinLowering(
		LLVMTypeConverter &typeConverter, int64_t addrLen)
		: ConvertOpToLLVMPattern(typeConverter), addrLen(addrLen) {}
	LogicalResult matchAndRewrite(MvinOp mvinOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Value input = mvinOp.getInput();
		Location loc = input.getLoc();
		MemRefType memRefType =
			dyn_cast<MemRefType>(mvinOp.getOperandTypes().front());
		llvm::ArrayRef<int64_t> memRefShape = memRefType.getShape();
		TypeRange resultType = mlir::TypeRange(rewriter.getIndexType());
		Value extractOp =
			rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(
				loc, resultType, input);
		IntegerType i64Type = rewriter.getI64Type();
		Value indexCastOp =
			rewriter.create<arith::IndexCastOp>(loc, i64Type, extractOp);
		Value spadAddrValue = mvinOp.getAddr();
		uint64_t number = getNumberFromValue(spadAddrValue);
		uint64_t spadAddrInt = (uint64_t)memRefShape[0] << (addrLen + 16) |
			(uint64_t)memRefShape[1] << addrLen | number;
		Value spad = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(spadAddrInt));
		rewriter.replaceOpWithNewOp<MvinIntrOp>(mvinOp, indexCastOp, spad);
		return success();
	}

  private:
	int64_t addrLen;
};

struct GemminiMvin2Lowering : public ConvertOpToLLVMPattern<Mvin2Op> {
	using ConvertOpToLLVMPattern<Mvin2Op>::ConvertOpToLLVMPattern;
	explicit GemminiMvin2Lowering(
		LLVMTypeConverter &typeConverter, int64_t addrLen)
		: ConvertOpToLLVMPattern(typeConverter), addrLen(addrLen) {}
	LogicalResult matchAndRewrite(Mvin2Op mvin2Op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Value input = mvin2Op.getInput();
		Location loc = input.getLoc();
		MemRefType memRefType =
			dyn_cast<MemRefType>(mvin2Op.getOperandTypes().front());
		llvm::ArrayRef<int64_t> memRefShape = memRefType.getShape();
		TypeRange resultType = mlir::TypeRange(rewriter.getIndexType());
		Value extractOp =
			rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(
				loc, resultType, input);
		IntegerType i64Type = rewriter.getI64Type();
		Value indexCastOp =
			rewriter.create<arith::IndexCastOp>(loc, i64Type, extractOp);
		Value spadAddrValue = mvin2Op.getAddr();
		uint64_t number = getNumberFromValue(spadAddrValue);
		uint64_t spadAddrInt = (uint64_t)memRefShape[0] << (addrLen + 16) |
			(uint64_t)memRefShape[1] << addrLen | number;
		Value spad = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(spadAddrInt));
		rewriter.replaceOpWithNewOp<Mvin2IntrOp>(mvin2Op, indexCastOp, spad);
		return success();
	}

  private:
	int64_t addrLen;
};

struct GemminiMvin3Lowering : public ConvertOpToLLVMPattern<Mvin3Op> {
	using ConvertOpToLLVMPattern<Mvin3Op>::ConvertOpToLLVMPattern;
	explicit GemminiMvin3Lowering(
		LLVMTypeConverter &typeConverter, int64_t addrLen)
		: ConvertOpToLLVMPattern(typeConverter), addrLen(addrLen) {}
	LogicalResult matchAndRewrite(Mvin3Op mvin3Op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Value input = mvin3Op.getInput();
		Location loc = input.getLoc();
		MemRefType memRefType =
			dyn_cast<MemRefType>(mvin3Op.getOperandTypes().front());
		llvm::ArrayRef<int64_t> memRefShape = memRefType.getShape();
		TypeRange resultType = mlir::TypeRange(rewriter.getIndexType());
		Value extractOp =
			rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(
				loc, resultType, input);
		IntegerType i64Type = rewriter.getI64Type();
		Value indexCastOp =
			rewriter.create<arith::IndexCastOp>(loc, i64Type, extractOp);
		Value spadAddrValue = mvin3Op.getAddr();
		uint64_t number = getNumberFromValue(spadAddrValue);
		uint64_t spadAddrInt = (uint64_t)memRefShape[0] << (addrLen + 16) |
			(uint64_t)memRefShape[1] << addrLen | number;
		Value spad = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(spadAddrInt));
		rewriter.replaceOpWithNewOp<Mvin3IntrOp>(mvin3Op, indexCastOp, spad);
		return success();
	}

  private:
	int64_t addrLen;
};

struct GemminiMvoutLowering : public ConvertOpToLLVMPattern<MvoutOp> {
	using ConvertOpToLLVMPattern<MvoutOp>::ConvertOpToLLVMPattern;
	explicit GemminiMvoutLowering(
		LLVMTypeConverter &typeConverter, int64_t addrLen)
		: ConvertOpToLLVMPattern(typeConverter), addrLen(addrLen) {}
	LogicalResult matchAndRewrite(MvoutOp mvoutOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Value output = mvoutOp.getOutput();
		TypeRange resultType = mlir::TypeRange(rewriter.getIndexType());
		Location loc = mvoutOp.getLoc();
		Value extractOp =
			rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(
				loc, resultType, output);
		IntegerType i64Type = rewriter.getI64Type();
		Value indexCastOp =
			rewriter.create<arith::IndexCastOp>(loc, i64Type, extractOp);
		Value spadAddr = mvoutOp.getAddr();
		uint64_t number = getNumberFromValue(spadAddr);
		MemRefType memRefType =
			dyn_cast<MemRefType>(mvoutOp.getOperandTypes().front());
		llvm::ArrayRef<int64_t> memRefShape = memRefType.getShape();
		uint64_t spadAddrInt = (uint64_t)memRefShape[0] << (addrLen + 16) |
			(uint64_t)memRefShape[1] << addrLen | number;
		Value newSpad = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(spadAddrInt));
		rewriter.replaceOpWithNewOp<MvoutIntrOp>(mvoutOp, indexCastOp, newSpad);
		return success();
	}

  private:
	int64_t addrLen;
};

struct GemminiPreloadZerosLowering
	: public ConvertOpToLLVMPattern<PreloadZerosOp> {
	using ConvertOpToLLVMPattern<PreloadZerosOp>::ConvertOpToLLVMPattern;
	explicit GemminiPreloadZerosLowering(
		LLVMTypeConverter &typeConverter, int64_t dim, int64_t addrLen)
		: ConvertOpToLLVMPattern(typeConverter), dim(dim), addrLen(addrLen) {}
	LogicalResult matchAndRewrite(PreloadZerosOp preloadZerosOp,
		OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
		Value addr = preloadZerosOp.getAddr();
		Value cRows = preloadZerosOp.getCRows();
		Value cCols = preloadZerosOp.getCCols();
		Location loc = preloadZerosOp.getLoc();
		uint64_t addrInt = getNumberFromValue(addr);
		uint64_t cRowsInt = getNumberFromValue(cRows);
		uint64_t cColsInt = getNumberFromValue(cCols);
		uint64_t rs1 = (uint64_t)dim << (addrLen + 16) |
			(uint64_t)dim << addrLen | (uint64_t)-1;
		uint64_t rs2 =
			cRowsInt << (addrLen + 16) | cColsInt << (addrLen) | addrInt;
		Value rs1Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs1));
		Value rs2Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs2));
		rewriter.replaceOpWithNewOp<PreloadIntrOp>(
			preloadZerosOp, rs1Value, rs2Value);
		return success();
	}

  private:
	int64_t dim;
	int64_t addrLen;
};

struct GemminiPreloadLowering : public ConvertOpToLLVMPattern<PreloadOp> {
	using ConvertOpToLLVMPattern<PreloadOp>::ConvertOpToLLVMPattern;
	explicit GemminiPreloadLowering(
		LLVMTypeConverter &typeConverter, int64_t addrLen)
		: ConvertOpToLLVMPattern(typeConverter), addrLen(addrLen) {}
	LogicalResult matchAndRewrite(PreloadOp preloadOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Value bdAddr = preloadOp.getBdAddr();
		Value cAddr = preloadOp.getCAddr();
		Value bdCols = preloadOp.getBdCols();
		Value bdRows = preloadOp.getBdRows();
		Value cCols = preloadOp.getCCols();
		Value cRows = preloadOp.getCRows();
		Location loc = preloadOp.getLoc();
		uint64_t bdAddrInt = getNumberFromValue(bdAddr);
		uint64_t cAddrInt = getNumberFromValue(cAddr);
		uint64_t bdColsInt = getNumberFromValue(bdCols);
		uint64_t bdRowsInt = getNumberFromValue(bdRows);
		uint64_t cColsInt = getNumberFromValue(cCols);
		uint64_t cRowsInt = getNumberFromValue(cRows);
		uint64_t rs1 = bdRowsInt << (addrLen + 16) | bdColsInt << addrLen |
			(uint64_t)bdAddrInt;
		uint64_t rs2 = cRowsInt << (addrLen + 16) | cColsInt << addrLen |
			(uint64_t)cAddrInt;
		Value rs1Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs1));
		Value rs2Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs2));
		rewriter.replaceOpWithNewOp<PreloadIntrOp>(
			preloadOp, rs1Value, rs2Value);
		return success();
	}

  private:
	int64_t addrLen;
};

struct GemminiComputePreloadedLowering
	: public ConvertOpToLLVMPattern<ComputePreloadedOp> {
	using ConvertOpToLLVMPattern<ComputePreloadedOp>::ConvertOpToLLVMPattern;
	explicit GemminiComputePreloadedLowering(
		LLVMTypeConverter &typeConverter, int64_t addrLen)
		: ConvertOpToLLVMPattern(typeConverter), addrLen(addrLen) {}
	LogicalResult matchAndRewrite(ComputePreloadedOp computePreloadedOp,
		OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
		Value aAddr = computePreloadedOp.getAAddr();
		Value bdAddr = computePreloadedOp.getBdAddr();
		Value aRows = computePreloadedOp.getARows();
		Value aCols = computePreloadedOp.getACols();
		Value bdRows = computePreloadedOp.getBdRows();
		Value bdCols = computePreloadedOp.getBdCols();
		Location loc = computePreloadedOp.getLoc();
		uint64_t aAddrInt = getNumberFromValue(aAddr);
		uint64_t bdAddrInt = getNumberFromValue(bdAddr);
		uint64_t aRowsInt = getNumberFromValue(aRows);
		uint64_t aColsInt = getNumberFromValue(aCols);
		uint64_t bdRowsInt = getNumberFromValue(bdRows);
		uint64_t bdColsInt = getNumberFromValue(bdCols);
		uint64_t rs1 =
			aRowsInt << (addrLen + 16) | aColsInt << addrLen | aAddrInt;
		uint64_t rs2 =
			bdRowsInt << (addrLen + 16) | bdColsInt << addrLen | bdAddrInt;
		Value rs1Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs1));
		Value rs2Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs2));
		rewriter.replaceOpWithNewOp<ComputePreloadedIntrOp>(
			computePreloadedOp, rs1Value, rs2Value);
		return success();
	}

  private:
	int64_t addrLen;
};

struct GemminiComputeAccumulatedLowering
	: public ConvertOpToLLVMPattern<ComputeAccumulatedOp> {
	using ConvertOpToLLVMPattern<ComputeAccumulatedOp>::ConvertOpToLLVMPattern;
	explicit GemminiComputeAccumulatedLowering(
		LLVMTypeConverter &typeConverter, int64_t addrLen)
		: ConvertOpToLLVMPattern(typeConverter), addrLen(addrLen) {}
	LogicalResult matchAndRewrite(ComputeAccumulatedOp computeAccumulatedOp,
		OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
		Value aAddr = computeAccumulatedOp.getAAddr();
		Value bdAddr = computeAccumulatedOp.getBdAddr();
		Value aRows = computeAccumulatedOp.getARows();
		Value aCols = computeAccumulatedOp.getACols();
		Value bdRows = computeAccumulatedOp.getBdRows();
		Value bdCols = computeAccumulatedOp.getBdCols();
		Location loc = computeAccumulatedOp.getLoc();
		uint64_t aAddrInt = getNumberFromValue(aAddr);
		uint64_t bdAddrInt = getNumberFromValue(bdAddr);
		uint64_t aRowsInt = getNumberFromValue(aRows);
		uint64_t aColsInt = getNumberFromValue(aCols);
		uint64_t bdRowsInt = getNumberFromValue(bdRows);
		uint64_t bdColsInt = getNumberFromValue(bdCols);
		uint64_t rs1 =
			aRowsInt << (addrLen + 16) | aColsInt << addrLen | aAddrInt;
		uint64_t rs2 =
			bdRowsInt << (addrLen + 16) | bdColsInt << addrLen | bdAddrInt;
		Value rs1Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs1));
		Value rs2Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs2));
		rewriter.replaceOpWithNewOp<ComputeAccumulatedIntrOp>(
			computeAccumulatedOp, rs1Value, rs2Value);

		return success();
	}

  private:
	int64_t addrLen;
};

// IREE's metadata op preserves binding byte offsets until binding optimization
// is complete. Its offset is in elements and includes subview offsets, including
// runtime workgroup indices. Extract the pointer from the returned zero-offset
// base, then add the offset exactly once. Do not walk back separately to the
// binding.
static Value getElementAddress(
	Value memref, Location loc, OpBuilder &rewriter) {
	auto metadata = rewriter.create<
		mlir::iree_compiler::IREE::Codegen::ExtractStridedMetadataOp>(
		loc, memref);
	Value base = rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(
		loc, metadata.getBaseBuffer());
	auto type = cast<MemRefType>(memref.getType());
	Value bytes = rewriter.create<arith::ConstantIndexOp>(
		loc, type.getElementTypeBitWidth() / 8);
	Value offset =
		rewriter.create<arith::MulIOp>(loc, metadata.getOffset(), bytes);
	Value pointer = rewriter.create<arith::AddIOp>(loc, base, offset);
	return rewriter.create<arith::IndexCastOp>(
		loc, rewriter.getI64Type(), pointer);
}

class GemminiTileMatMulLowering : public ConvertOpToLLVMPattern<TileMatMulOp> {
	void gemminiLoopWs(size_t i, size_t j, size_t k, size_t padI, size_t padJ,
		size_t padK, Value &a, Value &b, Value &d, Value &c, size_t aRowStride,
		size_t bRowStride, size_t dRowStride, size_t cRowStride,
		bool aTranspose, bool bTranspose, bool fullC, bool lowD,
		bool exAccumulate, int act, TileMatMulOp &tileMatMulOp,
		ConversionPatternRewriter &rewriter) const {
		// loopWsConfigBounds instruction.
		uint64_t rs1 =
			(uint64_t)padK << 32 | (uint64_t)padJ << 16 | (uint64_t)padI;
		uint64_t rs2 = (uint64_t)k << 32 | (uint64_t)j << 16 | (uint64_t)i;
		IntegerType i64Type = rewriter.getI64Type();
		Location loc = a.getLoc();
		Value rs1Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs1));
		Value rs2Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(rs2));
		rewriter.create<LoopWsConfigBoundsIntrOp>(loc, rs1Value, rs2Value);
		// loopWsConfigAddrsAB instruction.
		rewriter.create<LoopWsConfigAddrsABIntrOp>(loc, a, b);
		// loopWsConfigAddrsDC instruction
		rewriter.create<LoopWsConfigAddrsDCIntrOp>(loc, d, c);
		// loopWsConfigStridesAB instruction
		rs1Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(aRowStride));
		rs2Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(bRowStride));
		rewriter.create<LoopWsConfigStridesABIntrOp>(loc, rs1Value, rs2Value);
		// loopWsConfigStrideDC instruction
		rs1Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(dRowStride));
		rs2Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(cRowStride));
		rewriter.create<LoopWsConfigStridesDCIntrOp>(loc, rs1Value, rs2Value);
		const int aSpadId = 0;
		const int bSpadId = 0;
		const int isResadd = 0;
		rs1 = (uint64_t)aSpadId << 18 | (uint64_t)bSpadId << 16 |
			(uint64_t)act << 8 | lowD << 2 | (fullC) << 1 | exAccumulate;
		rs2 = isResadd << 2 | bTranspose << 1 | aTranspose;
		rs1Value = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(rs1));
		rs2Value = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(rs2));
		rewriter.create<LoopWsIntrOp>(loc, rs1Value, rs2Value);
	}

	void spTiledMatmulWs(Value &a, Value &b, Value &d, Value &c,
		scale_t aScaleFactor, scale_t bScaleFactor, scale_acc_t dScaleFactor,
		size_t i, size_t j, size_t k, size_t padI, size_t padJ, size_t padK,
		size_t strideA, size_t strideB, size_t strideD, size_t strideC,
		bool aTranspose, bool bTranspose, bool fullC, bool lowD, bool noBias,
		bool repeatingBias, int act, TileMatMulOp &tileMatMulOp,
		ConversionPatternRewriter &rewriter) const {
		// The target's narrow-output LoopMatmulStC requires I and J tile
		// counts to be multiples of tilesPerMxBlock (2 for DIM=16).  That is
		// not true for general edge tiles.  Use the canonical explicit WS
		// sequence from gemmini.h::sp_tiled_matmul_ws instead: MVIN3(D),
		// MVIN2(B), MVIN(A), PRELOAD/COMPUTE with a garbage D operand, and
		// MVOUT after the final K tile.  This keeps weight-stationary
		// semantics (required when hardcode_d_to_garbage_addr=true) without
		// relying on the LOOP_WS controller's MX-block store restriction.
		const uint32_t aSpAddrStart = 0;
		const uint32_t bSpAddrStart = BANK_NUM * bankRows - k * j * dim;
		const uint32_t dSpAddrStart = 1u << (addrLen - 1);
		const uint32_t cSpAddrStart =
			(3u << (addrLen - 2)) | ((uint32_t)fullC << (addrLen - 3));
		const size_t maxBlockLen =
			clampSingleBlockMvin ? 1u : (MAX_BYTES / (dim * sizeOfElemT));
		const size_t maxBlockLenAcc =
			clampSingleBlockMvin ? 1u : (MAX_BYTES / (dim * sizeOfAccT));
		const size_t aBlocks = aTranspose ? std::min(i, maxBlockLen)
											: std::min(k, maxBlockLen);
		const size_t bBlocks = bTranspose ? std::min(k, maxBlockLen)
											: std::min(j, maxBlockLen);
		const size_t dBlocks =
			lowD ? std::min(j, maxBlockLen) : std::min(j, maxBlockLenAcc);
		const size_t cBlocks = fullC ? 1u : std::min(j, maxBlockLen);
		const size_t sizeofD = lowD ? sizeOfElemT : sizeOfAccT;
		const size_t sizeofC = fullC ? sizeOfAccT : sizeOfElemT;
		Location loc = a.getLoc();
		const bool dAddrNull = llvm::dyn_cast<arith::ConstantOp>(d.getDefiningOp()) &&
			getNumberFromValue(d) == 0;
		const bool cAddrNull = llvm::dyn_cast<arith::ConstantOp>(c.getDefiningOp()) &&
			getNumberFromValue(c) == 0;

		// Make preceding CPU stores (notably synthesized zero bias) visible to
		// Gemmini DMA before the first load.
		insertFence(loc, rewriter);

		if (!dAddrNull && !noBias) {
			for (size_t ii = 0; ii < i; ++ii) {
				const size_t rows = dim - (ii == i - 1 ? padI : 0);
				for (size_t jj = 0; jj < j; jj += dBlocks) {
					const size_t biasRow = repeatingBias ? 0 : ii;
					const size_t offset =
						(biasRow * strideD + jj) * dim * sizeofD;
					const uint32_t spAddr =
						dSpAddrStart + (ii * j + jj) * dim;
					const size_t blocks = std::min(dBlocks, j - jj);
					const size_t cols =
						blocks * dim - (jj + blocks >= j ? padJ : 0);
					gemminiMvinOffset<Mvin3IntrOp>(
						d, offset, spAddr, cols, rows, addrLen, rewriter);
				}
			}
		}

		for (size_t kk = 0; kk < k; ++kk) {
			for (size_t jj = 0; jj < j; ++jj) {
				for (size_t ii = 0; ii < i; ++ii) {
					const uint32_t aSpAddr = aTranspose
						? aSpAddrStart + (kk * i + ii) * dim
						: aSpAddrStart + (ii * k + kk) * dim;
					const uint32_t bSpAddr = bTranspose
						? bSpAddrStart + (jj * k + kk) * dim
						: bSpAddrStart + (kk * j + jj) * dim;
					const uint32_t cSpAddr = cSpAddrStart + (ii * j + jj) * dim;

					if (aTranspose) {
						if (jj == 0 && ii % aBlocks == 0) {
							const size_t blocks = std::min(aBlocks, i - ii);
							const size_t offset =
								(kk * strideA + ii) * dim * sizeOfElemT;
							const size_t cols = blocks * dim -
								(ii + blocks >= i ? padI : 0);
							const size_t rows = dim - (kk == k - 1 ? padK : 0);
							gemminiMvinOffset(
								a, offset, aSpAddr, cols, rows, addrLen, rewriter);
						}
					} else if (jj == 0 && kk % aBlocks == 0) {
						const size_t blocks = std::min(aBlocks, k - kk);
						const size_t offset =
							(ii * strideA + kk) * dim * sizeOfElemT;
						const size_t cols =
							blocks * dim - (kk + blocks >= k ? padK : 0);
						const size_t rows = dim - (ii == i - 1 ? padI : 0);
						gemminiMvinOffset(
							a, offset, aSpAddr, cols, rows, addrLen, rewriter);
					}

					if (bTranspose) {
						if (ii == 0 && kk % bBlocks == 0) {
							const size_t blocks = std::min(bBlocks, k - kk);
							const size_t offset =
								(jj * strideB + kk) * dim * sizeOfElemT;
							const size_t cols = blocks * dim -
								(kk + blocks >= k ? padK : 0);
							const size_t rows = dim - (jj == j - 1 ? padJ : 0);
							gemminiMvinOffset<Mvin2IntrOp>(
								b, offset, bSpAddr, cols, rows, addrLen, rewriter);
						}
					} else if (ii == 0 && jj % bBlocks == 0) {
						const size_t blocks = std::min(bBlocks, j - jj);
						const size_t offset =
							(kk * strideB + jj) * dim * sizeOfElemT;
						const size_t cols =
							blocks * dim - (jj + blocks >= j ? padJ : 0);
						const size_t rows = dim - (kk == k - 1 ? padK : 0);
						gemminiMvinOffset<Mvin2IntrOp>(
							b, offset, bSpAddr, cols, rows, addrLen, rewriter);
					}

					uint32_t outSpAddr = cSpAddr;
					const bool noBiasNewMatrix = noBias && !dAddrNull && kk == 0;
					if (noBiasNewMatrix)
						outSpAddr &= ~(1u << (addrLen - 2));
					const uint32_t preSpAddr = ii == 0 ? bSpAddr : GARBAGE_ADDR;
					const size_t aCols = dim - (kk == k - 1 ? padK : 0);
					const size_t aRows = dim - (ii == i - 1 ? padI : 0);
					const size_t bCols = dim - (jj == j - 1 ? padJ : 0);
					const size_t bRows = dim - (kk == k - 1 ? padK : 0);
					const size_t cCols = bCols;
					const size_t cRows = aRows;
					auto constant = [&](uint64_t value) {
						return rewriter.create<arith::ConstantOp>(
							loc, rewriter.getI64IntegerAttr(value));
					};
					Value preAddrOp = constant(preSpAddr);
					Value outAddrOp = constant(outSpAddr);
					Value bRowsOp = constant(bRows);
					Value bColsOp = constant(bCols);
					Value cRowsOp = constant(cRows);
					Value cColsOp = constant(cCols);
					rewriter.create<PreloadOp>(loc, preAddrOp, outAddrOp,
						bRowsOp, bColsOp, cRowsOp, cColsOp);
					Value aAddrOp = constant(aSpAddr);
					Value garbageOp = constant(GARBAGE_ADDR);
					Value aRowsOp = constant(aRows);
					Value aColsOp = constant(aCols);
					Value dimOp = constant(dim);
					if (ii == 0) {
						rewriter.create<ComputePreloadedOp>(loc, aAddrOp, garbageOp,
							aRowsOp, aColsOp, dimOp, dimOp);
					} else {
						rewriter.create<ComputeAccumulatedOp>(loc, aAddrOp, garbageOp,
							aRowsOp, aColsOp, dimOp, dimOp);
					}

					if (!cAddrNull && kk == k - 1 &&
						(act != LAYERNORM && act != SOFTMAX) &&
						(jj == j - 1 || jj % cBlocks == cBlocks - 1)) {
						const size_t roundedJ = (jj / cBlocks) * cBlocks;
						const size_t blocks = std::min(cBlocks, j - roundedJ);
						const size_t offset =
							(ii * strideC + roundedJ) * dim * sizeofC;
						const uint32_t roundedCSpAddr =
							cSpAddrStart + (ii * j + roundedJ) * dim;
						const size_t cols = blocks * dim -
							(roundedJ + blocks >= j ? padJ : 0);
						gemminiMvoutOffset(c, offset, roundedCSpAddr, cols, cRows,
							addrLen, rewriter);
					}
				}
			}
		}
	}

	// Tiling functions
	void spTiledMatmulOs(Value &a, Value &b, Value &d, Value &c,
		scale_t aScaleFactor, scale_t bScaleFactor, scale_acc_t dScaleFactor,
		size_t i, size_t j, size_t k, size_t padI, size_t padJ, size_t padK,
		size_t strideA, size_t strideB, size_t strideD, size_t strideC,
		bool aTranspose, bool bTranspose, bool fullC, bool lowD, bool noBias,
		bool repeatingBias, int act, TileMatMulOp &tileMatMulOp,
		ConversionPatternRewriter &rewriter) const {
		const uint32_t aSpAddrStart = 0;
		const uint32_t bSpAddrStart = BANK_NUM * bankRows - k * j * dim;
		const uint32_t dSpAddrStart = 1 << (addrLen - 1);
		const uint32_t cSpAddrStart =
			(3 << (addrLen - 2)) | (fullC << (addrLen - 3));

		// On hardware with a narrow MvinRs2.num_cols field
		// (mxGemmini-MMIO via RadianceGemminiOnlyConfig: only 6 bits, so
		// cols max is 63), `blocks * dim` must stay below the field cap.
		// Clamp to 1 so each MVIN issues with cols == dim (= 16 for our
		// configs). See `clampSingleBlockMvin` member comment for full
		// context.
		const size_t maxBlockLen =
			clampSingleBlockMvin ? 1u : (MAX_BYTES / (dim * 1));
		const size_t maxBlockLenAcc =
			clampSingleBlockMvin ? 1u : (MAX_BYTES / (dim * 4));

		const int aBlocks = k <= maxBlockLen ? k : maxBlockLen;
		const int bBlocks = j <= maxBlockLen ? j : maxBlockLen;
		const int dBlocks = j <= maxBlockLenAcc ? j : maxBlockLenAcc;

		Location loc = a.getLoc();
		bool dAddrNull = llvm::dyn_cast<arith::ConstantOp>(d.getDefiningOp()) &&
			getNumberFromValue(d) == 0;
		bool cAddrNull = llvm::dyn_cast<arith::ConstantOp>(c.getDefiningOp()) &&
			getNumberFromValue(c) == 0;

		// 2026-05-21 BUG A FIX (Phase 2 — coherency fence): emit fence
		// rw,rw BEFORE the first MVIN. This guarantees the worker CPU's
		// preceding stores (including LowerTileToISA's zero-init of the
		// D buffer on the stack) are visible to Gemmini's DMA at the
		// L2/DRAM coherency point. Without this fence, the CPU's L1
		// store buffer can still hold those zero-init values while
		// MVIN-D fires; the DMA reads stale (uninitialized) stack
		// memory and the accumulator picks up garbage as bias →
		// consistent wrong matmul output for dronet (the conv stack
		// reuses the same stack region across dispatches so the bytes
		// happen to be "consistent" garbage).
		// embedded_elf_loader.c also issues a `fence rw,rw` BEFORE
		// the dispatch ELF call, but that's separate — it covers the
		// runtime's binding-ptrs setup, not the dispatch's internal
		// stack stores.
		insertFence(loc, rewriter);

		// Move-in D — use port 0 (default MVIN / k_MVIN), CONFIG_LD id=0.
		// 2026-05-18: REVERTED the earlier mvin3/id=2 split. Upstream
		// `sp_tiled_matmul_os` in gemmini.h:447-467 uses
		// `gemmini_extended_mvin` (port 0, id=0 default) for D, B, AND A.
		// FireSim Shuttle's bitstream load controller does NOT distinguish
		// per-port stride state for the OS dataflow: issuing mvin2/mvin3
		// reads from uninitialised state_id slots, producing garbage
		// (-532341 observed for matmul_1x1x2048 with all-ones inputs vs
		// expected 2048). Match upstream: single port 0 + single
		// CONFIG_LD slot 0 reconfigured before each operand burst.
		if (!dAddrNull && !noBias) {
			const size_t dStride = repeatingBias ? 0 : strideD * sizeOfAccT;
			Value strideValue = rewriter.create<arith::ConstantOp>(
				loc, rewriter.getI64IntegerAttr(dStride));
			rewriter.create<ConfigLdOp>(
				loc, strideValue, llvm::APFloat((float)dScaleFactor));

			for (size_t i0 = 0; i0 < i; i0++) {
				for (size_t j0 = 0; j0 < j; j0 += dBlocks) {
					const size_t biasRow = repeatingBias ? 0 : i0;
					const size_t offset =
						(biasRow * strideD + j0) * dim * sizeOfAccT;
					const uint32_t dSpAddrAcc =
						dSpAddrStart + (i0 * j + j0) * dim;
					const size_t blocks = j0 + dBlocks <= j ? dBlocks : j - j0;
					const size_t cols =
						blocks * dim - (j0 + blocks >= j ? padJ : 0);
					const size_t rows = dim - (i0 == i - 1 ? padI : 0);
					gemminiMvinOffset(
						d, offset, dSpAddrAcc, cols, rows, addrLen, rewriter);
				}
			}
		}

		// Move-in B — same port 0, id=0 (see comment on Move-in D above).
		Value strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(strideB));
		rewriter.create<ConfigLdOp>(
			loc, strideValue, llvm::APFloat((float)bScaleFactor));
		for (size_t j0 = 0; j0 < j; j0 += bBlocks) {
			for (size_t k0 = 0; k0 < k; k0++) {
				const size_t offset = (k0 * strideB + j0) * dim * sizeOfElemT;
				const uint32_t bSpAddr = bSpAddrStart + (k0 * j + j0) * dim;
				const size_t blocks = j0 + bBlocks <= j ? bBlocks : j - j0;
				const size_t cols =
					blocks * dim - (j0 + blocks >= j ? padJ : 0);
				const size_t rows = dim - (k0 == k - 1 ? padK : 0);
				gemminiMvinOffset(
					b, offset, bSpAddr, cols, rows, addrLen, rewriter);
			}
		}

		// Move-in A
		strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(strideA));
		rewriter.create<ConfigLdOp>(
			loc, strideValue, llvm::APFloat((float)aScaleFactor));

		for (size_t i0 = 0; i0 < i; i0++) {
			for (size_t k0 = 0; k0 < k; k0 += aBlocks) {
				const size_t offset = (i0 * strideA + k0) * dim * sizeOfElemT;
				const uint32_t aSpAddr = aSpAddrStart + (i0 * k + k0) * dim;
				const size_t blocks = k0 + aBlocks <= k ? aBlocks : k - k0;
				const size_t cols =
					blocks * dim - (k0 + blocks >= k ? padK : 0);
				const size_t rows = dim - (i0 == i - 1 ? padI : 0);
				gemminiMvinOffset(
					a, offset, aSpAddr, cols, rows, addrLen, rewriter);
			}
		}

		for (size_t i0 = 0; i0 < i; i0++) {
			for (size_t j0 = 0; j0 < j; j0++) {
				const uint32_t cSpAddr = cSpAddrStart + (i0 * j + j0) * dim;
				for (size_t k0 = 0; k0 < k; k0++) {

					const uint32_t aSpAddr = aSpAddrStart + (i0 * k + k0) * dim;
					const uint32_t bSpAddr = bSpAddrStart + (k0 * j + j0) * dim;

					uint32_t outSpAddr = k0 == k - 1 ? cSpAddr : GARBAGE_ADDR;

					// 2026-05-21: previously tried k0 == 0 here (per agent
					// hypothesis), produced identical wrong hashes on FireSim.
					// Reverted to k0 == k - 1 which matches chipyard's
					// sp_tiled_matmul_os at gemmini.h:508. (WS path at
					// gemmini.h:638 uses k == 0, but OS path uses K-1.)
					// The bug is elsewhere — see tmp/bug_a_*.md.
					int noBiasNewMatrix = noBias && !dAddrNull && k0 == k - 1;
					if (noBiasNewMatrix) {
						outSpAddr &= ~(1 << (addrLen - 2));
					}

					const size_t aCols = dim - (k0 == k - 1 ? padK : 0);
					const size_t aRows = dim - (i0 == i - 1 ? padI : 0);
					const size_t bCols = dim - (j0 == j - 1 ? padJ : 0);
					const size_t bRows = dim - (k0 == k - 1 ? padK : 0);
					const size_t cCols = dim - (j0 == j - 1 ? padJ : 0);
					const size_t cRows = dim - (i0 == i - 1 ? padI : 0);

					Value aColsOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(aCols));
					Value aRowsOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(aRows));
					Value bColsOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(bCols));
					Value bRowsOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(bRows));
					Value cColsOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(cCols));
					Value cRowsOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(cRows));

					Value aSpAddrOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(aSpAddr));
					Value bSpAddrOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(bSpAddr));
					Value outSpAddrOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(outSpAddr));

					Value garbageAddrOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(GARBAGE_ADDR));
					Value dimOp = rewriter.create<arith::ConstantOp>(
						loc, rewriter.getI64IntegerAttr(dim));

					rewriter.create<PreloadOp>(loc, garbageAddrOp, outSpAddrOp,
						dimOp, dimOp, cRowsOp, cColsOp);

					if (k0 == 0) { // First iteration
						rewriter.create<ComputePreloadedOp>(loc, aSpAddrOp,
							bSpAddrOp, aRowsOp, aColsOp, bRowsOp, bColsOp);

					} else { // All other iterations
						rewriter.create<ComputeAccumulatedOp>(loc, aSpAddrOp,
							bSpAddrOp, aRowsOp, aColsOp, bRowsOp, bColsOp);
					}
				}
			}
		}

		// Move-out C
		if (!cAddrNull) {
			const size_t sizeof_C = fullC ? sizeOfAccT : sizeOfElemT;

			for (size_t i0 = 0; i0 < i; i0++) {
				for (size_t j0 = 0; j0 < j; j0++) {
					const size_t offset = (i0 * strideC + j0) * dim * sizeof_C;
					const uint32_t cSpAddr = cSpAddrStart + (i0 * j + j0) * dim;

					const size_t cCols = dim - (j0 == j - 1 ? padJ : 0);
					const size_t cRows = dim - (i0 == i - 1 ? padI : 0);

					gemminiMvoutOffset(
						c, offset, cSpAddr, cCols, cRows, addrLen, rewriter);
				}
			}
		}
	}
	void tiledMatmulOuter(size_t dimI, size_t dimJ, size_t dimK, Value &A,
		Value &B, Value &D, Value &C, size_t strideA, size_t strideB,
		size_t strideD, size_t strideC, scale_t aScaleFactor,
		scale_t bScaleFactor, scale_acc_t dScaleFactor, size_t tileI,
		size_t tileJ, size_t tileK, int act, acc_scale_t scale,
		acc_scale_t bertScale, bool repeatingBias, bool aTranspose,
		bool bTranspose, bool fullC, bool lowD, uint8_t weightA, int dataflow,
		TileMatMulOp &tileMatMulOp, ConversionPatternRewriter &rewriter) const {
		const size_t dimIPadded = (dimI / dim + (dimI % dim != 0)) * dim;
		const size_t dimJPadded = (dimJ / dim + (dimJ % dim != 0)) * dim;
		const size_t dimKPadded = (dimK / dim + (dimK % dim != 0)) * dim;
		const size_t I0 =
			dimIPadded / (tileI * dim) + (dimIPadded % (tileI * dim) != 0);
		const size_t J0 =
			dimJPadded / (tileJ * dim) + (dimJPadded % (tileJ * dim) != 0);
		const size_t K0 =
			dimKPadded / (tileK * dim) + (dimKPadded % (tileK * dim) != 0);
		const size_t lastI = dimIPadded % (tileI * dim) == 0
			? tileI
			: (dimIPadded / dim) % tileI;
		const size_t lastJ = dimJPadded % (tileJ * dim) == 0
			? tileJ
			: (dimJPadded / dim) % tileJ;
		const size_t lastK = dimKPadded % (tileK * dim) == 0
			? tileK
			: (dimKPadded / dim) % tileK;
		const size_t paddingI = dimIPadded - dimI;
		const size_t paddingJ = dimJPadded - dimJ;
		const size_t paddingK = dimKPadded - dimK;
		// noBias = true when the D (bias) operand is an empty memref (shape
		// contains a 0). LowerBufferizedLinalgMatmulToTileMatmul synthesizes
		// a memref<0x0xi32> alloca for D when the source linalg.matmul has no
		// bias to thread through; without this check, spTiledMatmulOs would
		// MVIN 8x8xi32 of stack garbage from that alloca into the accumulator
		// and COMPUTE_PRELOADED would produce A·B + garbage instead of A·B.
		bool noBias = false;
		if (auto dMemRefType = llvm::dyn_cast<MemRefType>(
				tileMatMulOp.getDArray().getType())) {
			for (int64_t d : dMemRefType.getShape()) {
				if (d == 0) {
					noBias = true;
					break;
				}
			}
		}
		const size_t sizeofD = lowD ? sizeOfElemT : sizeOfAccT;
		const size_t sizeofC = fullC ? sizeOfAccT : sizeOfElemT;
		Location loc = tileMatMulOp.getLoc();
		llvm::APFloat accScaleIdentity((float)ACC_SCALE_IDENTITY);
		// cStride=1 spreads compute PE row i to accumulator row
		// (base_sp_addr + i). Without this, every PE row overwrites the same
		// accumulator slot — symptom: only row 0 of an NxM output ends up
		// populated post-MVOUT (libgemmini's compute() at gemmini.cc:642
		// computes `accumulator.at(base_sp_addr + c_stride * i).at(j)`, so
		// c_stride=0 collapses all i to row 0).
		// 2026-05-18 B-TRANSPOSE FIX: propagate the tile_matmul's
		// aTranspose/bTranspose attributes into CONFIG_EX bits 8/9.
		// Without this, the gemmini RoCC pipeline always decodes B in
		// K×N layout even when LowerTileToISA emits bTranspose=true.
		// (LowerBufferizedLinalgMatmulToTileMatmul inspects the
		// linalg.matmul indexing maps and sets bTranspose=true for
		// dronet's `(d1,d2)` rhs indexing, but the attribute was
		// dropped on the floor here.)
		rewriter.create<ConfigExOp>(loc, /*dataflow = */ dataflow,
			/*sysAct = */ act & 3,
			/*sysShift = */ 0, accScaleIdentity, /*cStride = */ 1,
			/*aStride = */ 1,
			/*aTranspose = */ aTranspose,
			/*bTranspose = */ bTranspose);
		Value strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(strideC * sizeofC));
		rewriter.create<ConfigStOp>(
			loc, strideValue, act & 3, llvm::APFloat(scale));
		// Outer tiled_matmul_outer config — match upstream gemmini.h:784-786:
		//   gemmini_extended3_config_ld(stride_A * sizeof(elem_t), ..., 0);
		//   gemmini_extended3_config_ld(stride_B * sizeof(elem_t), ..., 1);
		//   gemmini_extended3_config_ld(D_stride, ..., 2);
		// Outer sets all three id slots; inner sp_tiled_matmul_os reconfigures
		// slot 0 before each MVIN burst (all MVINs go through port 0 / id=0).
		strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(strideA * sizeOfElemT));
		rewriter.create<ConfigLdOp>(
			loc, strideValue, llvm::APFloat(aScaleFactor), false, 0);
		strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(strideB * sizeOfElemT));
		rewriter.create<ConfigLdOp>(
			loc, strideValue, llvm::APFloat(bScaleFactor), false, 1);
		strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(strideD * sizeofD));
		rewriter.create<ConfigLdOp>(
			loc, strideValue, llvm::APFloat((float)dScaleFactor), lowD, 2);

		/*
		  Add config norm op
		*/
		if (act == IGELU) {
			const float sqrt_2 = 1.41421356237;
			const float S = bertScale;
			const float S_erf = (-0.2888 * ((S * S) / 2));

			const uint32_t qb = -1.769 / (S / sqrt_2);
			const uint32_t qc = 1.0 / S_erf;
			rewriter.create<ConfigNormOp>(loc, 0, 0, 0, 0, 0, qb, qc);
		}

		if (act == SOFTMAX) {
			const float a = 0.3585;
			const float b = 1.353;
			const float c = 0.344;

			const uint32_t qln2 = (int)(0.693147 / bertScale);
			const uint32_t qln2_inv = 65536 / qln2;
			const uint32_t qb = b / bertScale;
			const uint32_t qc = c / (a * bertScale * bertScale);
			rewriter.create<ConfigNormOp>(loc, qln2, 0, 0, 1, 0, qb, qc);
			rewriter.create<ConfigNormOp>(loc, qln2_inv, 1, 0, 1, 0, qb, qc);
		}

		for (size_t i0 = 0; i0 < I0; i0++)
			for (size_t j0 = 0; j0 < J0; j0++)
				for (size_t k0 = 0; k0 < K0; k0++) {
					Value pre;
					Location loc = A.getLoc();
					// 2026-05-18 ROOT-CAUSE FIX: match upstream
					// tiled_matmul_outer (gemmini.h:842-849) — pre is
					// NULL only on k0 != 0 (intermediate outer K
					// tiles); on k0 == 0 we always pass D + offset,
					// even when noBias is true.
					//
					// The earlier 2026-05-17 patch added "|| noBias"
					// to this condition. That made spTiledMatmulOs see
					// dAddrNull = true for the noBias case, which made
					// noBiasNewMatrix = (noBias && !dAddrNull) = false,
					// which left the cSpAddr OVERWRITE bit (bit 30)
					// SET. In libgemmini's compute() at gemmini.cc:631,
					//   bool acc_accum = (output_sp_addr >> 30) & 0x1;
					// bit 30 SET means ACCUMULATE: the PE drain ADDS
					// to the existing accumulator slot instead of
					// REPLACING it. Across outer-i0 iterations the
					// same cSpAddr is re-used, so each new tile's
					// A·B was being added on top of the previous
					// tile's result. Symptom verified on Spike with
					// matmul_196x32x32, all-ones inputs: rows 0-15
					// produced K, rows 16-31 produced 2K, ... up
					// to rows 192-195 producing 13K (one outer M-tile
					// per K added). Reverting to upstream semantics
					// (pre = D + offset on k0=0 regardless of noBias)
					// makes noBiasNewMatrix evaluate true on the last
					// inner k iteration, which clears bit 30 (OVERWRITE
					// mode) so the PE drain REPLACES the accumulator.
					//
					// The MVIN-D guard inside spTiledMatmulOs already
					// uses `!dAddrNull && !noBias`, so passing a non-
					// null D here does NOT cause spurious bias loads
					// when noBias is true.
					if (k0 != 0) {
						IntegerAttr preAttr = rewriter.getI64IntegerAttr(0);
						pre = rewriter.create<arith::ConstantOp>(
							loc, rewriter.getI64Type(), preAttr);
					} else {
						size_t biasRow = repeatingBias ? 0 : i0 * tileI * dim;
						size_t offset =
							(biasRow * strideD + j0 * tileJ * dim) * sizeofD;
						IntegerAttr offsetAttr =
							rewriter.getI64IntegerAttr(offset);
						Value offsetValue = rewriter.create<arith::ConstantOp>(
							loc, rewriter.getI64Type(), offsetAttr);
						pre = rewriter.create<arith::AddIOp>(
							loc, rewriter.getI64Type(), D, offsetValue);
					}

					Value out;
					if (k0 == K0 - 1) {
						size_t offset =
							(i0 * tileI * dim * strideC + j0 * tileJ * dim) *
							sizeofC;
						IntegerAttr offsetAttr =
							rewriter.getI64IntegerAttr(offset);
						Value offsetValue = rewriter.create<arith::ConstantOp>(
							loc, rewriter.getI64Type(), offsetAttr);
						out = rewriter.create<arith::AddIOp>(
							loc, rewriter.getI64Type(), C, offsetValue);
					} else {
						IntegerAttr outAttr = rewriter.getI64IntegerAttr(0);
						out = rewriter.create<arith::ConstantOp>(
							loc, rewriter.getI64Type(), outAttr);
					}
					const size_t i = i0 < I0 - 1 ? tileI : lastI;
					const size_t j = j0 < J0 - 1 ? tileJ : lastJ;
					const size_t k = k0 < K0 - 1 ? tileK : lastK;
					const size_t padI = i0 == I0 - 1 ? paddingI : 0;
					const size_t padJ = j0 == J0 - 1 ? paddingJ : 0;
					const size_t padK = k0 == K0 - 1 ? paddingK : 0;
					Value a;
					if (aTranspose) {
						size_t offset =
							(k0 * tileK * dim * strideA + i0 * tileI * dim) *
							sizeOfElemT;
						IntegerAttr offsetAttr =
							rewriter.getI64IntegerAttr(offset);
						Value offsetValue = rewriter.create<arith::ConstantOp>(
							loc, rewriter.getI64Type(), offsetAttr);
						a = rewriter.create<arith::AddIOp>(
							loc, rewriter.getI64Type(), A, offsetValue);
					} else {
						size_t offset =
							(i0 * tileI * dim * strideA + k0 * tileK * dim) *
							sizeOfElemT;
						IntegerAttr offsetAttr =
							rewriter.getI64IntegerAttr(offset);
						Value offsetValue = rewriter.create<arith::ConstantOp>(
							loc, rewriter.getI64Type(), offsetAttr);
						a = rewriter.create<arith::AddIOp>(
							loc, rewriter.getI64Type(), A, offsetValue);
					}
					Value b;
					if (bTranspose) {
						size_t offset =
							(j0 * tileJ * dim * strideB + k0 * tileK * dim) *
							sizeOfElemT;
						IntegerAttr offsetAttr =
							rewriter.getI64IntegerAttr(offset);
						Value offsetValue = rewriter.create<arith::ConstantOp>(
							loc, rewriter.getI64Type(), offsetAttr);
						b = rewriter.create<arith::AddIOp>(
							loc, rewriter.getI64Type(), B, offsetValue);
					} else {
						size_t offset =
							(k0 * tileK * dim * strideB + j0 * tileJ * dim) *
							sizeOfElemT;
						IntegerAttr offsetAttr =
							rewriter.getI64IntegerAttr(offset);
						Value offsetValue = rewriter.create<arith::ConstantOp>(
							loc, rewriter.getI64Type(), offsetAttr);
						b = rewriter.create<arith::AddIOp>(
							loc, rewriter.getI64Type(), B, offsetValue);
					}
					if (dataflow == OUTPUT_STATIONARY) {
						spTiledMatmulOs(a, b, pre, out, aScaleFactor,
							bScaleFactor, dScaleFactor, i, j, k, padI, padJ,
							padK, strideA, strideB, strideD, strideC,
							aTranspose, bTranspose, fullC, lowD, noBias,
							repeatingBias, act, tileMatMulOp, rewriter);
					} else { // WS
						spTiledMatmulWs(a, b, pre, out, aScaleFactor,
							bScaleFactor, dScaleFactor, i, j, k, padI, padJ,
							padK, strideA, strideB, strideD, strideC,
							aTranspose, bTranspose, fullC, lowD, noBias,
							repeatingBias, act, tileMatMulOp, rewriter);
					}
				}
		IntegerAttr flushAttr = rewriter.getI64IntegerAttr(0);
		Value flushValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64Type(), flushAttr);
		rewriter.replaceOpWithNewOp<FlushIntrOp>(
			tileMatMulOp, flushValue, flushValue);
		return;
	}

	// Phase 8 LOOP_WS lowering — host outer-loop variant.
	//
	// 2026-05-25 ROOT-CAUSE FIX (see tmp/loop_ws_debug/INVESTIGATION_LOG.md):
	// The previous single-shot variant passed the whole matmul dims to ONE
	// LOOP_WS RoCC opcode. libgemmini's loop_ws() (gemmini.cc:720) and the
	// FireSim RTL enforce a strict double-buffering contract:
	//   (I*K + K*J)*DIM <= BANK_NUM*bankRows/2 AND I*J <= ACC_ROWS/2
	// dronet's matmul_16x128x1152 (I=1, J=8, K=72) violates this with
	// SPAD footprint 10368 > 8192. The libgemmini handler aborts with
	// "LOOP_WS bounds were too large for double-buffering". The hardware
	// likewise cannot maintain double-buffering and produces wrong output.
	//
	// Canonical chipyard `tiled_matmul_outer` (gemmini.h:692) handles
	// this by wrapping `gemmini_loop_ws` in a host I0/J0/K0 triple loop
	// where each tile satisfies the contract; the caller picks
	// `tile_I/tile_J/tile_K` accordingly. We do the same here, reusing
	// the per-call-site greedy heuristic that already enforces SPAD/acc
	// budgets (see LegalizeForLLVMExport.cpp:~1894 — same heuristic
	// feeds the per-tile OS path).
	//
	// Per tile we emit the 6 LOOP_WS RoCC instructions (BOUNDS + ADDRS_AB
	// + ADDRS_DC + STRIDES_AB + STRIDES_DC + LOOP_WS opcode). Config
	// (CONFIG_EX, CONFIG_ST, CONFIG_LD×3, fence) is hoisted ONCE before
	// the loop because Gemmini retains those settings between LOOP_WS
	// invocations (matches gemmini.h:734-738).
	void tiledMatmulOuterLoopWs(size_t dimI, size_t dimJ, size_t dimK, Value &A,
		Value &B, Value &D, Value &C, size_t strideA, size_t strideB,
		size_t strideD, size_t strideC, scale_t aScaleFactor,
		scale_t bScaleFactor, scale_acc_t dScaleFactor, size_t tileI,
		size_t tileJ, size_t tileK, int act, acc_scale_t scale,
		bool repeatingBias, bool aTranspose, bool bTranspose, bool fullC,
		bool lowD, TileMatMulOp &tileMatMulOp,
		ConversionPatternRewriter &rewriter) const {
		const size_t dimIPadded = (dimI / dim + (dimI % dim != 0)) * dim;
		const size_t dimJPadded = (dimJ / dim + (dimJ % dim != 0)) * dim;
		const size_t dimKPadded = (dimK / dim + (dimK % dim != 0)) * dim;
		const size_t I0 =
			dimIPadded / (tileI * dim) + (dimIPadded % (tileI * dim) != 0);
		const size_t J0 =
			dimJPadded / (tileJ * dim) + (dimJPadded % (tileJ * dim) != 0);
		const size_t K0 =
			dimKPadded / (tileK * dim) + (dimKPadded % (tileK * dim) != 0);
		const size_t lastI = dimIPadded % (tileI * dim) == 0
			? tileI
			: (dimIPadded / dim) % tileI;
		const size_t lastJ = dimJPadded % (tileJ * dim) == 0
			? tileJ
			: (dimJPadded / dim) % tileJ;
		const size_t lastK = dimKPadded % (tileK * dim) == 0
			? tileK
			: (dimKPadded / dim) % tileK;
		const size_t paddingI = dimIPadded - dimI;
		const size_t paddingJ = dimJPadded - dimJ;
		const size_t paddingK = dimKPadded - dimK;

		// noBias = true when D's static shape contains a 0 (empty memref).
		bool noBias = false;
		if (auto dMemRefType = llvm::dyn_cast<MemRefType>(
				tileMatMulOp.getDArray().getType())) {
			for (int64_t d : dMemRefType.getShape()) {
				if (d == 0) {
					noBias = true;
					break;
				}
			}
		}

		const size_t sizeofD = lowD ? sizeOfElemT : sizeOfAccT;
		const size_t sizeofC = fullC ? sizeOfAccT : sizeOfElemT;
		Location loc = tileMatMulOp.getLoc();
		IntegerType i64Type = rewriter.getI64Type();
		llvm::APFloat accScaleIdentity((float)ACC_SCALE_IDENTITY);

		// COHERENCY FENCE (kept from prior fix): per-tile OS issues a
		// `fence rw,rw` BEFORE the first MVIN. The fence guarantees the
		// worker CPU's preceding stores (linalg.fill's zero-init of the
		// stack-allocated D bias buffer in LowerTileToISA) are visible
		// at the L2/DRAM coherency point before Gemmini's DMA reads.
		insertFence(loc, rewriter);

		// Hoisted config — matches canonical tiled_matmul_outer
		// (gemmini.h:734-738). Gemmini retains these between LOOP_WS
		// invocations, so they need to be issued once per dispatch.
		rewriter.create<ConfigExOp>(loc, /*dataflow=*/WEIGHT_STATIONARY,
			/*sysAct=*/act & 3, /*sysShift=*/0, accScaleIdentity,
			/*cStride=*/1, /*aStride=*/1,
			/*aTranspose=*/aTranspose, /*bTranspose=*/bTranspose);

		const size_t dStrideBytes = (repeatingBias ? 0 : strideD) * sizeofD;

		// CONFIG_LD/CONFIG_ST want strides in BYTES.
		Value cStrideBytesV = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(strideC * sizeofC));
		rewriter.create<ConfigStOp>(
			loc, cStrideBytesV, act & 3, llvm::APFloat(scale));

		Value aStrideBytesV = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(strideA * sizeOfElemT));
		rewriter.create<ConfigLdOp>(
			loc, aStrideBytesV, llvm::APFloat(aScaleFactor), false, 0);
		Value bStrideBytesV = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(strideB * sizeOfElemT));
		rewriter.create<ConfigLdOp>(
			loc, bStrideBytesV, llvm::APFloat(bScaleFactor), false, 1);
		Value dStrideBytesV = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(dStrideBytes));
		rewriter.create<ConfigLdOp>(
			loc, dStrideBytesV, llvm::APFloat((float)dScaleFactor), lowD, 2);

		// 2026-05-26 ROOT-CAUSE FIX: LOOP_WS_CONFIG_STRIDES_AB/DC takes
		// strides in ELEMENTS, not bytes. libgemmini (gemmini.cc:740,
		// 752, 769, 800-801, 815-820, 856-857) shows the inner FSM
		// formula `loop_ws_X + (i*loop_ws_X_stride + j)*DIM*sizeof_X`,
		// which means X_stride is in element units; the FSM multiplies
		// by sizeof itself. Canonical chipyard's sp_tiled_matmul_ws line
		// 684 passes A_row_stride / B_row_stride / D_row_stride /
		// C_row_stride directly (they came in as element counts from
		// tiled_matmul_outer line 822-826).
		// Previously we passed BYTE strides — same as CONFIG_LD/ST —
		// which silently worked for any matmul where the internal I or
		// K outer-index was 1 (the bogus stride term multiplied by 0),
		// but crashed for unaligned dronet matmuls (matmul_3136x32x27,
		// matmul_196x32x288) where I_per_tile > 1: the MVOUT formula
		// `C + (i * loop_ws_C_stride) * DIM * sizeof_C` then resolves to
		// 4× the intended row stride and writes past the C buffer into
		// the Zephyr worker stack → return-address corruption →
		// mcause=1 mepc=corrupt.
		Value aStrideElemsV = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(strideA));
		Value bStrideElemsV = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(strideB));
		Value cStrideElemsV = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(strideC));
		Value dStrideElemsV = rewriter.create<arith::ConstantOp>(loc, i64Type,
			rewriter.getI64IntegerAttr(repeatingBias ? 0 : strideD));

		// Operand-reuse formula per canonical gemmini.h:783-792.
		// Only kicks in when the outer-tile count along one operand axis
		// is <= 2; alternation between spad-id 1 and 2 then keeps the
		// reused operand resident and skips redundant MVINs.
		// A lone tile has nothing to reuse. Naming a half would then only stop
		// back-to-back matmuls from overlapping.
		const bool isLoneTile = I0 * J0 * K0 == 1;
		const bool aReuse = !isLoneTile && (I0 * K0 <= 2);
		const bool bReuse = !isLoneTile && (J0 * K0 <= 2);

		for (size_t i0 = 0; i0 < I0; i0++) {
			for (size_t j0 = 0; j0 < J0; j0++) {
				for (size_t k0 = 0; k0 < K0; k0++) {
					// Per-tile bounds and padding.
					const size_t Ii = i0 < I0 - 1 ? tileI : lastI;
					const size_t Jj = j0 < J0 - 1 ? tileJ : lastJ;
					const size_t Kk = k0 < K0 - 1 ? tileK : lastK;
					const size_t padI = i0 == I0 - 1 ? paddingI : 0;
					const size_t padJ = j0 == J0 - 1 ? paddingJ : 0;
					const size_t padK = k0 == K0 - 1 ? paddingK : 0;

					// Per-tile A/B addresses (DRAM byte offsets).
					// Canonical operand-reuse via NULL address
					// (gemmini.h:819-820): when aReuse is active, pass A=NULL
					// for any j0 >= 1 so the hardware reuses the already-MVIN'd
					// A copy in SPAD. Same for bReuse with i0 >= 1.
					Value aAddr;
					if (aReuse && j0 >= 1) {
						aAddr = rewriter.create<arith::ConstantOp>(
							loc, i64Type, rewriter.getI64IntegerAttr(0));
					} else {
						size_t offset = aTranspose
							? (k0 * tileK * dim * strideA + i0 * tileI * dim) *
								sizeOfElemT
							: (i0 * tileI * dim * strideA + k0 * tileK * dim) *
								sizeOfElemT;
						Value offConst = rewriter.create<arith::ConstantOp>(
							loc, i64Type, rewriter.getI64IntegerAttr(offset));
						aAddr = rewriter.create<arith::AddIOp>(
							loc, i64Type, A, offConst);
					}
					Value bAddr;
					if (bReuse && i0 >= 1) {
						bAddr = rewriter.create<arith::ConstantOp>(
							loc, i64Type, rewriter.getI64IntegerAttr(0));
					} else {
						size_t offset = bTranspose
							? (j0 * tileJ * dim * strideB + k0 * tileK * dim) *
								sizeOfElemT
							: (k0 * tileK * dim * strideB + j0 * tileJ * dim) *
								sizeOfElemT;
						Value offConst = rewriter.create<arith::ConstantOp>(
							loc, i64Type, rewriter.getI64IntegerAttr(offset));
						bAddr = rewriter.create<arith::AddIOp>(
							loc, i64Type, B, offConst);
					}

					// D address: NULL on k0!=0 (intermediate K tile, no bias
					// mvin) and on noBias (no bias at all). Else D + per-tile
					// offset. ex_accumulate matches canonical: false only when
					// (noBias && k0==0) — the only case the accumulator must be
					// overwritten on first compute rather than accumulated
					// into.
					Value dAddr;
					if (k0 != 0 || noBias) {
						dAddr = rewriter.create<arith::ConstantOp>(
							loc, i64Type, rewriter.getI64IntegerAttr(0));
					} else {
						size_t biasRow = repeatingBias ? 0 : i0 * tileI * dim;
						size_t offset =
							(biasRow * strideD + j0 * tileJ * dim) * sizeofD;
						Value offConst = rewriter.create<arith::ConstantOp>(
							loc, i64Type, rewriter.getI64IntegerAttr(offset));
						dAddr = rewriter.create<arith::AddIOp>(
							loc, i64Type, D, offConst);
					}
					const bool exAccumulate = !(noBias && k0 == 0);

					// C address: NULL on intermediate K iters (output stays in
					// accumulator), else C + per-tile offset to drain on
					// k0==K0-1.
					Value cAddr;
					if (k0 == K0 - 1) {
						size_t offset =
							(i0 * tileI * dim * strideC + j0 * tileJ * dim) *
							sizeofC;
						Value offConst = rewriter.create<arith::ConstantOp>(
							loc, i64Type, rewriter.getI64IntegerAttr(offset));
						cAddr = rewriter.create<arith::AddIOp>(
							loc, i64Type, C, offConst);
					} else {
						cAddr = rewriter.create<arith::ConstantOp>(
							loc, i64Type, rewriter.getI64IntegerAttr(0));
					}

					// Spad-id alternation per canonical gemmini.h:789-792.
					int aSpadId = 0, bSpadId = 0;
					if (aReuse)
						aSpadId = ((i0 + k0) == 0) ? 1 : 2;
					if (bReuse)
						bSpadId = ((j0 + k0) == 0) ? 1 : 2;

					// Emit the 6 LOOP_WS RoCC instructions for this tile.
					uint64_t boundsRs1 = (uint64_t)padK << 32 |
						(uint64_t)padJ << 16 | (uint64_t)padI;
					uint64_t boundsRs2 =
						(uint64_t)Kk << 32 | (uint64_t)Jj << 16 | (uint64_t)Ii;

					// 2026-05-26 LOOP_WS RoCC emission trace.
					// Enabled when env var MERLIN_LOOPWS_TRACE=1 at compile
					// time. Dumps every per-tile (i0,j0,k0) parameter so we can
					// diff against canonical chipyard's `gemmini_loop_ws`
					// output.
					if (const char *e = std::getenv("MERLIN_LOOPWS_TRACE");
						e && e[0] != '0') {
						llvm::errs()
							<< "[loopws] matmul " << dimI << "x" << dimJ << "x"
							<< dimK << " (i0=" << i0 << " j0=" << j0
							<< " k0=" << k0 << ")"
							<< " I=" << Ii << " J=" << Jj << " K=" << Kk
							<< " padI=" << padI << " padJ=" << padJ
							<< " padK=" << padK << " aSpadId=" << aSpadId
							<< " bSpadId=" << bSpadId
							<< " exAcc=" << exAccumulate << " noBias=" << noBias
							<< " aTr=" << aTranspose << " bTr=" << bTranspose
							<< " strideA=" << strideA << " strideB=" << strideB
							<< " strideC=" << strideC << " strideD=" << strideD
							<< " sizeOfElemT=" << sizeOfElemT
							<< " sizeofC=" << sizeofC << " sizeofD=" << sizeofD
							<< " dStrideBytes=" << dStrideBytes
							<< " boundsRs1=0x"
							<< llvm::format_hex_no_prefix(boundsRs1, 16)
							<< " boundsRs2=0x"
							<< llvm::format_hex_no_prefix(boundsRs2, 16)
							<< "\n";
					}
					Value boundsRs1V = rewriter.create<arith::ConstantOp>(
						loc, i64Type, rewriter.getI64IntegerAttr(boundsRs1));
					Value boundsRs2V = rewriter.create<arith::ConstantOp>(
						loc, i64Type, rewriter.getI64IntegerAttr(boundsRs2));
					rewriter.create<LoopWsConfigBoundsIntrOp>(
						loc, boundsRs1V, boundsRs2V);

					rewriter.create<LoopWsConfigAddrsABIntrOp>(
						loc, aAddr, bAddr);
					rewriter.create<LoopWsConfigAddrsDCIntrOp>(
						loc, dAddr, cAddr);

					rewriter.create<LoopWsConfigStridesABIntrOp>(
						loc, aStrideElemsV, bStrideElemsV);
					rewriter.create<LoopWsConfigStridesDCIntrOp>(
						loc, dStrideElemsV, cStrideElemsV);

					const int isResadd = 0;
					uint64_t rs1 = (uint64_t)aSpadId << 18 |
						(uint64_t)bSpadId << 16 | (uint64_t)(act & 0xFF) << 8 |
						((lowD ? 1u : 0u) << 2) | ((fullC ? 1u : 0u) << 1) |
						(exAccumulate ? 1u : 0u);
					uint64_t rs2 = (uint64_t)isResadd << 2 |
						((bTranspose ? 1u : 0u) << 1) | (aTranspose ? 1u : 0u);
					Value loopWsRs1 = rewriter.create<arith::ConstantOp>(
						loc, i64Type, rewriter.getI64IntegerAttr(rs1));
					Value loopWsRs2 = rewriter.create<arith::ConstantOp>(
						loc, i64Type, rewriter.getI64IntegerAttr(rs2));
					rewriter.create<LoopWsIntrOp>(loc, loopWsRs1, loopWsRs2);
				}
			}
		}
	}

	// Spad-source LOOP_WS — port of gemmini.h's gemmini_loop_ws_spad macro
	// (used by matmul_ws_mx_generic.c on mxGemmini). Emits an explicit
	// pre-MVIN sweep for A and B into scratchpad, then a 3-instruction
	// LOOP_WS preconfig that drives only compute+store inside the loop
	// FSM. This is the path mxGemmini's hardware actually supports for
	// `narrow_type=true` matmuls — the DRAM-source variant
	// (tiledMatmulOuterLoopWs) is not wired into LoopMatmul.scala's load
	// FSM request bundles for MX format.
	void tiledMatmulOuterLoopWsSpad(size_t dimI, size_t dimJ, size_t dimK,
		Value &A, Value &B, Value &D, Value &C, size_t strideA, size_t strideB,
		size_t strideD, size_t strideC, scale_t aScaleFactor,
		scale_t bScaleFactor, scale_acc_t dScaleFactor, int act,
		acc_scale_t scale, bool repeatingBias, bool aTranspose, bool bTranspose,
		bool fullC, bool lowD, TileMatMulOp &tileMatMulOp,
		ConversionPatternRewriter &rewriter) const {
		const size_t I = (dimI + dim - 1) / dim;
		const size_t J = (dimJ + dim - 1) / dim;
		const size_t K = (dimK + dim - 1) / dim;
		const size_t padI = I * dim - dimI;
		const size_t padJ = J * dim - dimJ;
		const size_t padK = K * dim - dimK;

		bool noBias = false;
		if (auto dMemRefType = llvm::dyn_cast<MemRefType>(
				tileMatMulOp.getDArray().getType())) {
			for (int64_t d : dMemRefType.getShape()) {
				if (d == 0) {
					noBias = true;
					break;
				}
			}
		}

		const size_t sizeofD = lowD ? sizeOfElemT : sizeOfAccT;
		(void)sizeofD;
		(void)fullC;
		Location loc = tileMatMulOp.getLoc();
		IntegerType i64Type = rewriter.getI64Type();
		// 2026-05-08: ACC_SCALE_IDENTITY in our headers is 1.0f, but
		// gemmini-mx's gemmini_params.h redefines it to 0 for the MX
		// path (compare `software/libgemmini/gemmini_params.h:1.0`
		// vs `software/gemmini-rocc-tests/include/gemmini_params.h:0`).
		// matmul_tiled_fp8.c (verified working on RadianceGemminiOnlyConfig
		// in 19s) emits CONFIG_EX rs1 = 0x1c004 with the high 32 bits =
		// 0x00000000 — i.e., `acc_scale = 0`. Setting acc_scale to 1.0f
		// (= 0x3F800000) instead is what's been hanging us, because
		// mxGemmini interprets non-zero acc_scale as a real per-block
		// scale mask and stalls waiting for matching SF data.
		llvm::APFloat accScaleIdentityMx(0.0f);

		// Spad layout (matches matmul_tiled_fp8.c:60-65, the working FP8
		// reference). C goes to a *scratchpad* address (not the
		// accumulator) — mxGemmini's BF16 output is written into spad
		// memory and read back from the SoC-mapped spad window at
		// 0x40000000 + spad_addr*2. The runner reads the BF16 result
		// directly without an explicit MVOUT.
		//   a_base = 0
		//   b_base_end = BANK_NUM * bankRows  (top of the spad)
		//   c_spad_addr = 128                 (matmul_tiled_fp8.c:71)
		const uint32_t aSpAddrStart = 0;
		const uint32_t bSpAddrEnd = BANK_NUM * bankRows;
		const uint32_t cSpadAddr = 128;

		// 1) CONFIG_EX — weight-stationary; mxFormat fields packed by
		//    GemminiConfigExLowering. acc_scale forced to 0 for MX
		//    (see comment above). 2026-05-25 also propagate
		//    aTranspose/bTranspose for parity with the per-tile path.
		rewriter.create<ConfigExOp>(loc, /*dataflow=*/WEIGHT_STATIONARY,
			/*sysAct=*/act & 3, /*sysShift=*/0, accScaleIdentityMx,
			/*cStride=*/1, /*aStride=*/1,
			/*aTranspose=*/aTranspose, /*bTranspose=*/bTranspose);

		// 2) CONFIG_ST — output stride. Stride in bytes between output
		// rows in DRAM. matmul_tiled_fp8.c uses bf16-packed-as-uint64_t
		// (4 bf16 per word), so stride = OUT_COLS * sizeof(uint64_t) =
		// (M/4) * 8 = M*2 = 32 for our M=16 case. We emit
		// strideC * 2 (= bf16 size) here regardless of the IREE-side
		// output element type because mxGemmini's WS-MX datapath only
		// writes bf16 into spad.
		Value strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(strideC * 2));
		// 2026-05-08: gemmini-mx's MVIN_SCALE_IDENTITY is 0 (not 1.0).
		// matmul_tiled_fp8.c calls gemmini_config_st(stride) which
		// expands to CONFIG_ST with rs2[63:32]=0 (acc_scale=0). Force
		// scale=0 here for the MX path. Same applies to CONFIG_LD scale.
		llvm::APFloat mvinScaleIdentityMx(0.0f);
		rewriter.create<ConfigStOp>(
			loc, strideValue, /*act=*/0, mvinScaleIdentityMx);

		// 3) CONFIG_LD A + pre-MVIN every A tile to a_base + (i*K + k)*dim.
		// MX path: force single-block MVIN (one tile per MVIN call) to
		// match the matmul_tiled_fp8.c reference layout. Multi-block
		// MVIN places adjacent K-tiles in interleaved spad rows, which
		// LOOP_WS_CONFIG_SPAD_AB doesn't expect; the rectangular K-tile
		// case (16x16x32 with I=J=1, K=2) produces non-uniform output
		// otherwise. The square 32x32x32 case happens to still work
		// because all tiles are identical, but the layout is wrong.
		const int aBlocks = 1;
		const int bBlocks = 1;

		// Opt-in IREE-binding trace. Pair with the runtime's
		// MERLIN_DISPATCH_DEBUG-built loader to read these stores back at
		// MERLIN_DEBUG_BINDING_TRACE_ADDR. Off in production.
		if (dispatchDebug) {
			auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
			auto emitTrace = [&](uint64_t dramAddr, Value v) {
				Value addrConst = rewriter.create<LLVM::ConstantOp>(
					loc, i64Type, rewriter.getI64IntegerAttr(dramAddr));
				Value ptr =
					rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, addrConst);
				rewriter.create<LLVM::StoreOp>(loc, v, ptr,
					/*alignment=*/0, /*isVolatile=*/true);
			};
			Value sentinel = rewriter.create<LLVM::ConstantOp>(loc, i64Type,
				rewriter.getI64IntegerAttr(
					(int64_t)MERLIN_DEBUG_BINDING_TRACE_SENTINEL));
			emitTrace(MERLIN_DEBUG_BINDING_TRACE_ADDR + 0x00ULL, sentinel);
			emitTrace(MERLIN_DEBUG_BINDING_TRACE_ADDR + 0x08ULL, A);
			emitTrace(MERLIN_DEBUG_BINDING_TRACE_ADDR + 0x10ULL, B);
			emitTrace(MERLIN_DEBUG_BINDING_TRACE_ADDR + 0x18ULL, C);
		}

		strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(strideA * sizeOfElemT));
		rewriter.create<ConfigLdOp>(
			loc, strideValue, mvinScaleIdentityMx, false, 0);
		for (size_t i0 = 0; i0 < I; i0++) {
			for (size_t k0 = 0; k0 < K; k0 += aBlocks) {
				const size_t offset = (i0 * strideA + k0) * dim * sizeOfElemT;
				const uint32_t aSpAddr = aSpAddrStart + (i0 * K + k0) * dim;
				const size_t blocks = k0 + aBlocks <= K ? aBlocks : K - k0;
				const size_t cols =
					blocks * dim - (k0 + blocks >= K ? padK : 0);
				const size_t rows = dim - (i0 == I - 1 ? padI : 0);
				gemminiMvinOffset(
					A, offset, aSpAddr, cols, rows, addrLen, rewriter);
			}
		}

		// 4) CONFIG_LD B + pre-MVIN every B tile to bSpAddrEnd from the top
		//    down (b_addr_start = bSpAddrEnd - K*J*dim per
		//    LoopMatmul.scala:388). Note: matmul_tiled_fp8.c omits a B
		//    CONFIG_LD because A and B happen to share the same stride
		//    (MATMUL_M*sizeof(elem_t)) — we still emit it for safety.
		strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(strideB * sizeOfElemT));
		rewriter.create<ConfigLdOp>(
			loc, strideValue, mvinScaleIdentityMx, false, 1);
		const uint32_t bSpAddrStart = bSpAddrEnd - K * J * dim;
		for (size_t k0 = 0; k0 < K; k0++) {
			for (size_t j0 = 0; j0 < J; j0 += bBlocks) {
				const size_t offset = (k0 * strideB + j0) * dim * sizeOfElemT;
				const uint32_t bSpAddr = bSpAddrStart + (k0 * J + j0) * dim;
				const size_t blocks = j0 + bBlocks <= J ? bBlocks : J - j0;
				const size_t cols =
					blocks * dim - (j0 + blocks >= J ? padJ : 0);
				const size_t rows = dim - (k0 == K - 1 ? padK : 0);
				gemminiMvinOffset(
					B, offset, bSpAddr, cols, rows, addrLen, rewriter);
			}
		}

		// 5) LOOP_WS_CONFIG_BOUNDS — same packing as DRAM-source variant.
		uint64_t boundsRs1 =
			(uint64_t)padK << 32 | (uint64_t)padJ << 16 | (uint64_t)padI;
		uint64_t boundsRs2 =
			(uint64_t)K << 32 | (uint64_t)J << 16 | (uint64_t)I;
		Value boundsRs1Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(boundsRs1));
		Value boundsRs2Value = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(boundsRs2));
		rewriter.create<LoopWsConfigBoundsIntrOp>(
			loc, boundsRs1Value, boundsRs2Value);

		// 6) LOOP_WS_CONFIG_SPAD_AB — A_spad_addr / B_spad_end_addr.
		Value aSpAddrValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(aSpAddrStart));
		Value bSpEndValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(bSpAddrEnd));
		rewriter.create<LoopWsConfigSpadABIntrOp>(
			loc, aSpAddrValue, bSpEndValue);

		// 7) LOOP_WS — packed control words per gemmini_loop_ws_spad.
		// 2026-05-08: matmul_tiled_fp8.c calls this with full_C=false,
		// low_D=false, ex_accumulate=false, NO_ACTIVATION, no transpose,
		// skips=0x38 (ldA|ldB|ldD), spad_only=1, C in spad. Override the
		// caller-supplied fullC/lowD/exAccumulate for the MX path because
		// mxGemmini's compute writes BF16 into spad, not i32 into the
		// accumulator.
		// rs1: (a_spad_id<<18) | (b_spad_id<<16) | (act<<8) |
		//      (low_D<<2) | (full_C<<1) | ex_accumulate
		// rs2: (C_spad_addr<<32) | 0x200 (spad_only) |
		//      (skip_mask=0x38) |
		//      (is_resadd<<2) | (B_transpose<<1) | A_transpose
		const int aSpadId = 0;
		const int bSpadId = 0;
		const int isResadd = 0;
		(void)noBias;
		(void)fullC;
		(void)lowD;
		const bool mxFullC = false;
		const bool mxLowD = false;
		const bool mxExAccumulate = false;
		const int mxAct = 0; // NO_ACTIVATION
		const uint64_t skipMask = 0x38ULL; // skip ldA, ldB, ldD
		const uint64_t spadOnly = 0x200ULL; // bit 9
		uint64_t rs1 = (uint64_t)aSpadId << 18 | (uint64_t)bSpadId << 16 |
			(uint64_t)(mxAct & 0xFF) << 8 | ((mxLowD ? 1u : 0u) << 2) |
			((mxFullC ? 1u : 0u) << 1) | (mxExAccumulate ? 1u : 0u);
		uint64_t rs2 = ((uint64_t)cSpadAddr << 32) | spadOnly | skipMask |
			((uint64_t)isResadd << 2) | ((bTranspose ? 1u : 0u) << 1) |
			(aTranspose ? 1u : 0u);
		Value loopWsRs1 = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(rs1));
		Value loopWsRs2 = rewriter.create<arith::ConstantOp>(
			loc, i64Type, rewriter.getI64IntegerAttr(rs2));
		rewriter.create<LoopWsIntrOp>(loc, loopWsRs1, loopWsRs2);

		// 8) Pre-FLUSH + per-cell bf16-read + bf16→i32 integer-only widen
		// + i32 store, iterating directly over SMEM. mxGemmini's WS-MX
		// LOOP_WS with spad_only=1 writes bf16 results into the
		// memory-mapped scratchpad window at SMEM_BASE (0x40000000) +
		// cSpadAddr*16 bytes/row. After the FLUSH busy-wait we read
		// each bf16 from SMEM, decode its integer value via shifts
		// (no FP — bare-metal dispatch ELF may have mstatus.FS=0), and
		// write to bvC. Iterates high-index → low so wider i32 stores
		// don't clobber SMEM (which is the source, not bvC).
		// Decode formula for normal bf16 (sign, exp ∈ [127, 158], mant):
		//   m = mant | 0x80                  ; implicit leading 1
		//   shift = 134 - exp                ; 7-bit mantissa + bias
		//   if shift >= 0: v = m >> shift
		//   else:           v = m << -shift
		//   if exp == 0:    v = 0            ; zero/denormal
		//   if sign:        v = -v
		// Selects (not branches) so no block-split inside the pattern.
		{
			Value flushZero = rewriter.create<arith::ConstantOp>(
				loc, i64Type, rewriter.getI64IntegerAttr(0));
			rewriter.create<FlushIntrOp>(loc, flushZero, flushZero);

			auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
			auto i16Ty = rewriter.getIntegerType(16);
			auto i32Ty = rewriter.getI32Type();

			const uint64_t smemBaseAddr =
				0x40000000ULL + (uint64_t)cSpadAddr * 16ULL;
			const size_t numCells = dimI * dimJ;

			Value cZeroI32 = rewriter.create<LLVM::ConstantOp>(
				loc, i32Ty, rewriter.getI32IntegerAttr(0));
			Value c0x7F = rewriter.create<LLVM::ConstantOp>(
				loc, i32Ty, rewriter.getI32IntegerAttr(0x7F));
			Value c0x80 = rewriter.create<LLVM::ConstantOp>(
				loc, i32Ty, rewriter.getI32IntegerAttr(0x80));
			Value c0xFF = rewriter.create<LLVM::ConstantOp>(
				loc, i32Ty, rewriter.getI32IntegerAttr(0xFF));
			Value c7 = rewriter.create<LLVM::ConstantOp>(
				loc, i32Ty, rewriter.getI32IntegerAttr(7));
			Value c15 = rewriter.create<LLVM::ConstantOp>(
				loc, i32Ty, rewriter.getI32IntegerAttr(15));
			Value c134 = rewriter.create<LLVM::ConstantOp>(
				loc, i32Ty, rewriter.getI32IntegerAttr(134));

			// Unroll: emit straight-line code per cell. For 16x16=256 cells
			// this is ~13 LLVM ops × 256 = ~3300 ops. Bounded and avoids
			// block splits inside the conversion pattern. Iterate high→low
			// so wide i32 stores don't overwrite bf16 source bytes (the
			// source lives in SMEM here, separate from bvC, so this is
			// safety paranoia not correctness).
			for (int64_t cell = (int64_t)numCells - 1; cell >= 0; --cell) {
				Value srcConst = rewriter.create<LLVM::ConstantOp>(loc, i64Type,
					rewriter.getI64IntegerAttr(
						(int64_t)(smemBaseAddr + (uint64_t)cell * 2ULL)));
				Value srcPtr =
					rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, srcConst);
				Value bf16Val =
					rewriter.create<LLVM::LoadOp>(loc, i16Ty, srcPtr,
						/*alignment=*/0, /*isVolatile=*/true);
				Value ext = rewriter.create<LLVM::ZExtOp>(loc, i32Ty, bf16Val);

				// sign = ext >> 15
				Value sign = rewriter.create<LLVM::LShrOp>(loc, ext, c15);
				// exp = (ext >> 7) & 0xFF
				Value expShift = rewriter.create<LLVM::LShrOp>(loc, ext, c7);
				Value exp = rewriter.create<LLVM::AndOp>(loc, expShift, c0xFF);
				// mant = (ext & 0x7F) | 0x80
				Value mantOnly = rewriter.create<LLVM::AndOp>(loc, ext, c0x7F);
				Value m = rewriter.create<LLVM::OrOp>(loc, mantOnly, c0x80);
				// shift = 134 - exp ; right-shift count
				Value rshift = rewriter.create<LLVM::SubOp>(loc, c134, exp);
				// lshift = exp - 134 ; left-shift count
				Value lshift = rewriter.create<LLVM::SubOp>(loc, exp, c134);
				// rRes = m >> rshift  (saturated to 0 for huge rshift OK on
				// RV64I)
				Value rRes = rewriter.create<LLVM::LShrOp>(loc, m, rshift);
				// lRes = m << lshift
				Value lRes = rewriter.create<LLVM::ShlOp>(loc, m, lshift);
				// shiftIsPos = exp > 134
				Value shiftIsPos = rewriter.create<LLVM::ICmpOp>(
					loc, LLVM::ICmpPredicate::ugt, exp, c134);
				Value v0 = rewriter.create<LLVM::SelectOp>(
					loc, shiftIsPos, lRes, rRes);
				// expIsZero = exp == 0
				Value expIsZero = rewriter.create<LLVM::ICmpOp>(
					loc, LLVM::ICmpPredicate::eq, exp, cZeroI32);
				Value v1 = rewriter.create<LLVM::SelectOp>(
					loc, expIsZero, cZeroI32, v0);
				// neg = -v1 ; final = sign ? neg : v1
				Value zero = cZeroI32;
				Value neg = rewriter.create<LLVM::SubOp>(loc, zero, v1);
				Value signIsOne = rewriter.create<LLVM::ICmpOp>(
					loc, LLVM::ICmpPredicate::ne, sign, cZeroI32);
				Value finalVal =
					rewriter.create<LLVM::SelectOp>(loc, signIsOne, neg, v1);

				// Store to bvC + cell*4
				Value offI32 = rewriter.create<LLVM::ConstantOp>(loc, i64Type,
					rewriter.getI64IntegerAttr((int64_t)cell * 4));
				Value dstAddr = rewriter.create<LLVM::AddOp>(loc, C, offI32);
				Value dstPtr =
					rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, dstAddr);
				rewriter.create<LLVM::StoreOp>(loc, finalVal, dstPtr,
					/*alignment=*/0, /*isVolatile=*/true);
			}
		}
		(void)padJ;
		(void)padI;
	}

	size_t tiledMatmulTotalSpadRows(size_t I, size_t J, size_t K) const {
		return (I * K + K * J) * dim;
	}

	size_t tiledMatmulTotalAccRows(size_t I, size_t J) const {
		return (I * J) * dim;
	}

	struct LoopWsMatmul {
		size_t dimI, dimJ, dimK;
		// Bytes between rows of A and B, and of C and D.
		size_t strideA, strideB, strideC;
		size_t sizeOfC;
		bool aTranspose, bTranspose, hasBias, inLoop;
	};

	// Memory requests for `count` rows of `bytes` bytes, which start `offset`
	// bytes into rows `stride` apart. Gemmini splits a row every 64 bytes, and a
	// request cannot cross a 64-byte line.
	static size_t loadRequests(
		size_t count, size_t bytes, size_t offset, size_t stride) {
		if (offset % 64 == 0 && stride % 64 == 0)
			return count * llvm::divideCeil(bytes, 64);
		return count * (bytes / 64 * 2 + (bytes % 64 != 0));
	}

	// Estimated cycles of a LOOP_WS matmul with tiles of I x J x K blocks. The
	// weights were fitted to 240 tiles of 21 matmuls on a U250, where the tile
	// they rank first is within 2% of the fastest one.
	double loopWsCycles(
		const LoopWsMatmul &op, size_t I, size_t J, size_t K) const {
		const double sharedBank = 1.1;
		const size_t tileI = I * dim, tileJ = J * dim, tileK = K * dim;
		const size_t numI = llvm::divideCeil(op.dimI, tileI);
		const size_t numJ = llvm::divideCeil(op.dimJ, tileJ);
		const size_t numK = llvm::divideCeil(op.dimK, tileK);
		// tiledMatmulOuterLoopWs loads an operand once when it has at most two
		// tiles.
		const bool keepA = numI * numK <= 2, keepB = numJ * numK <= 2;
		// A grows from the bottom of half the scratchpad and B from the top. Banks
		// have one port, so a bank that holds both slows the array down.
		const bool sharesBank = std::max(I, J) * tileK >
			static_cast<size_t>(BANK_NUM * bankRows / 4);

		auto loadCycles = [&](size_t rows, size_t cols, size_t col,
							  size_t numCols, size_t stride) {
			return kLoadRequestCycles *
				loadRequests(rows, cols * sizeOfElemT, col * sizeOfElemT, stride) +
				(cols < numCols ? kPartialRowCycles * rows : 0);
		};
		double cycles = 0, lastCompute = 0, lastStore = 0;
		for (size_t i = 0; i < op.dimI; i += tileI) {
			const size_t rows = std::min(tileI, op.dimI - i);
			for (size_t j = 0; j < op.dimJ; j += tileJ) {
				const size_t cols = std::min(tileJ, op.dimJ - j);
				const size_t colBlocks = llvm::divideCeil(cols, dim);
				for (size_t k = 0; k < op.dimK; k += tileK) {
					const size_t depth = std::min(tileK, op.dimK - k);
					double loads = 0, stores = 0;
					if (!keepA || j == 0)
						loads += op.aTranspose
							? loadCycles(depth, rows, i, op.dimI, op.strideA)
							: loadCycles(rows, depth, k, op.dimK, op.strideA);
					if (!keepB || i == 0)
						loads += op.bTranspose
							? loadCycles(cols, depth, k, op.dimK, op.strideB)
							: loadCycles(depth, cols, j, op.dimJ, op.strideB);
					if (op.hasBias && k == 0)
						loads += kLoadRequestCycles * rows * colBlocks;
					if (k + tileK >= op.dimK)
						stores = kStoreRequestCycles *
								loadRequests(rows, cols * op.sizeOfC, j * op.sizeOfC,
									op.strideC) +
							(cols < op.dimJ ? kPartialRowCycles * rows : 0);
					// Gemmini loads a tile while it computes the previous one.
					cycles += std::max({lastCompute, loads, lastStore});
					lastCompute = kTileStartCycles +
						llvm::divideCeil(rows, dim) * colBlocks *
							llvm::divideCeil(depth, dim) * dim *
							(sharesBank ? sharedBank : 1.0);
					lastStore = stores;
				}
			}
		}
		return cycles + lastCompute + lastStore;
	}

	// The cheapest tile that fits half of the scratchpad and accumulator. Among
	// tiles within 1% of it, the largest one.
	std::array<size_t, 3> pickLoopWsTile(const LoopWsMatmul &op) const {
		const size_t maxI = llvm::divideCeil(op.dimI, dim);
		const size_t maxJ = llvm::divideCeil(op.dimJ, dim);
		const size_t maxK = llvm::divideCeil(op.dimK, dim);
		const size_t accBlocks = accRows / 2 / dim;
		const size_t spadBlocks = BANK_NUM * bankRows / 2 / dim;
		// In a loop, whole matmuls overlap each other. Several tiles of one matmul
		// can need a fence before the next.
		if (op.inLoop && maxI * maxJ <= accBlocks &&
			(maxI + maxJ) * maxK <= spadBlocks)
			return {maxI, maxJ, maxK};
		SmallVector<std::pair<double, std::array<size_t, 3>>> tiles;
		for (size_t I = 1; I <= std::min(maxI, accBlocks); ++I) {
			for (size_t J = 1; J <= std::min(maxJ, accBlocks / I); ++J) {
				const size_t fitK = std::min(maxK, spadBlocks / (I + J));
				if (fitK == 0)
					continue;
				// The deepest tile, and even splits. Each also rounded to whole
				// 64-byte lines.
				const size_t line = std::max<size_t>(1, 64 / (dim * sizeOfElemT));
				const size_t splits = llvm::divideCeil(maxK, fitK);
				llvm::SmallSetVector<size_t, 6> depths;
				depths.insert(fitK);
				if (fitK > line)
					depths.insert(fitK / line * line);
				for (size_t n : {splits, splits + 1}) {
					const size_t even = llvm::divideCeil(maxK, n);
					depths.insert(even);
					if (llvm::alignTo(even, line) <= fitK)
						depths.insert(llvm::alignTo(even, line));
				}
				for (size_t K : depths)
					tiles.push_back({loopWsCycles(op, I, J, K), {I, J, K}});
			}
		}
		const double best = llvm::min_element(tiles)->first;
		std::array<size_t, 3> pick = {0, 0, 0};
		for (auto &[cycles, tile] : tiles)
			if (cycles <= best * 1.01 &&
				tile[0] * tile[1] * tile[2] > pick[0] * pick[1] * pick[2])
				pick = tile;
		return pick;
	}

  public:
	using ConvertOpToLLVMPattern<TileMatMulOp>::ConvertOpToLLVMPattern;
	explicit GemminiTileMatMulLowering(LLVMTypeConverter &typeConverter,
		int64_t dim, int64_t addrLen, int64_t accRows, int64_t bankRows,
		size_t sizeOfElemT, size_t sizeOfAccT,
		bool clampSingleBlockMvin = false, bool useLoopWs = false,
		int64_t mxFormat = -1, bool dispatchDebug = false)
		: ConvertOpToLLVMPattern(typeConverter), dim(dim), addrLen(addrLen),
		  accRows(accRows), bankRows(bankRows), sizeOfElemT(sizeOfElemT),
		  sizeOfAccT(sizeOfAccT), clampSingleBlockMvin(clampSingleBlockMvin),
		  useLoopWs(useLoopWs), mxFormat(mxFormat),
		  dispatchDebug(dispatchDebug) {}
	LogicalResult matchAndRewrite(TileMatMulOp tileMatMulOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		size_t dbPartitionRows = ((BANK_NUM * bankRows / 2) / 2);
		size_t dbMatsInPartition = (dbPartitionRows / dim);
		size_t dbMatsInAcc((accRows / 2) / dim);
		size_t dbMaxTileIJ((size_t)sqrt(dbMatsInAcc));
		size_t dbMaxTileK(dbMatsInPartition / dbMaxTileIJ);

		Value aArray = tileMatMulOp.getAArray();
		Value bArray = tileMatMulOp.getBArray();
		Value cArray = tileMatMulOp.getCArray();
		Value dArray = tileMatMulOp.getDArray();
		MemRefType aArrayType = dyn_cast<MemRefType>(aArray.getType());
		MemRefType bArrayType = dyn_cast<MemRefType>(bArray.getType());
		MemRefType cArrayType = dyn_cast<MemRefType>(cArray.getType());
		MemRefType dArrayType = dyn_cast<MemRefType>(dArray.getType());
        Location loc = tileMatMulOp.getLoc();
        IntegerType i64Type = rewriter.getI64Type();
        // A workgroup tile is a view, not a packed allocation. Keep the
        // physical row stride, and reject layouts the DMA cannot express.
        auto rowStride = [](MemRefType type) -> FailureOr<int64_t> {
          if (type.hasStaticShape() && type.getNumElements() == 0)
            return int64_t(0);
          SmallVector<int64_t> strides;
          int64_t offset;
          if (type.getRank() != 2 ||
              failed(type.getStridesAndOffset(strides, offset)) ||
              strides[1] != 1 || ShapedType::isDynamic(strides[0]) ||
              strides[0] < 0)
            return failure();
          return strides[0];
        };
        auto aStride = rowStride(aArrayType), bStride = rowStride(bArrayType);
        auto cStride = rowStride(cArrayType), dStride = rowStride(dArrayType);
        if (failed(aStride) || failed(bStride) || failed(cStride) || failed(dStride))
          return tileMatMulOp.emitOpError(
              "requires static nonnegative row strides and unit inner strides");
        auto address = [&](Value memref) {
          return getElementAddress(memref, loc, rewriter);
        };
        Value aArrayindexCastOp = address(aArray);
        Value bArrayindexCastOp = address(bArray);
        Value cArrayindexCastOp = address(cArray);
        Value dArrayindexCastOp = address(dArray);
		// 2026-05-21 Bug A fix attempt: explicitly mask bit 63 of every
		// mvin/mvout rs1 derivative. The chipyard Gemmini RTL's DMA address
		// register does NOT mask bit 63 (LoadController.scala:102 +
		// DMA.scala:251 — paddrBits=56 so bits 56-63 are undefined when set).
		// Setting bit 63 in rs1 causes DMA to silently misread for offset!=0
		// cases. The toggle is added by upstream MemRefToLLVM/ArithToLLVM
		// (PtrToIntOp + signed IndexCastOp) — we mask it here, at the point all
		// addresses converge to i64, so subsequent ops preserve our cleared
		// bit-63.
		{
			Value mask = rewriter.create<arith::ConstantOp>(
				loc, i64Type, rewriter.getI64IntegerAttr(0x7FFFFFFFFFFFFFFFLL));
			aArrayindexCastOp =
				rewriter.create<arith::AndIOp>(loc, aArrayindexCastOp, mask);
			bArrayindexCastOp =
				rewriter.create<arith::AndIOp>(loc, bArrayindexCastOp, mask);
			cArrayindexCastOp =
				rewriter.create<arith::AndIOp>(loc, cArrayindexCastOp, mask);
			dArrayindexCastOp =
				rewriter.create<arith::AndIOp>(loc, dArrayindexCastOp, mask);
		}
		// Opt-in Bug A matmul-operand trace. Emits volatile stores of the
		// computed MLIR-level i64 A/B/C/D addresses (post-applySubspanOffset,
		// pre-bit-63-toggle — the eventual mvin rs1 will have bit 63 set on
		// top of these) to MERLIN_DEBUG_MATMUL_TRACE_ADDR. The runtime's
		// [mtrace] probe reads them back. Off in production.
		if (dispatchDebug) {
			auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
			auto emitMatmulTrace = [&](uint64_t dramAddr, Value v) {
				Value addrConst = rewriter.create<LLVM::ConstantOp>(
					loc, i64Type, rewriter.getI64IntegerAttr(dramAddr));
				Value ptr =
					rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, addrConst);
				rewriter.create<LLVM::StoreOp>(loc, v, ptr,
					/*alignment=*/0, /*isVolatile=*/true);
			};
			Value sentinel = rewriter.create<LLVM::ConstantOp>(loc, i64Type,
				rewriter.getI64IntegerAttr(
					(int64_t)MERLIN_DEBUG_MATMUL_TRACE_SENTINEL));
			emitMatmulTrace(MERLIN_DEBUG_MATMUL_TRACE_ADDR + 0x00ULL, sentinel);
			emitMatmulTrace(
				MERLIN_DEBUG_MATMUL_TRACE_ADDR + 0x08ULL, aArrayindexCastOp);
			emitMatmulTrace(
				MERLIN_DEBUG_MATMUL_TRACE_ADDR + 0x10ULL, bArrayindexCastOp);
			emitMatmulTrace(
				MERLIN_DEBUG_MATMUL_TRACE_ADDR + 0x18ULL, cArrayindexCastOp);
			emitMatmulTrace(
				MERLIN_DEBUG_MATMUL_TRACE_ADDR + 0x20ULL, dArrayindexCastOp);
		}
		llvm::ArrayRef<int64_t> aArrayShape = aArrayType.getShape();
		llvm::ArrayRef<int64_t> bArrayShape = bArrayType.getShape();
		size_t dimI = aArrayShape[0];
		size_t dimK = aArrayShape[1];
		size_t dimJ = bArrayShape[1];
		size_t strideA = *aStride;
		size_t strideB = *bStride;
		size_t strideC = *cStride;
		size_t strideD = *dStride;
		scale_t aScaleFactor = tileMatMulOp.getAScaleFactor().convertToFloat();
		scale_t bScaleFactor = tileMatMulOp.getBScaleFactor().convertToFloat();
		scale_acc_t dScaleFactor =
			tileMatMulOp.getDScaleFactor().convertToFloat();
		int act = tileMatMulOp.getAct();
		acc_scale_t scale = tileMatMulOp.getAccScale().convertToFloat();
		acc_scale_t bertScale = tileMatMulOp.getBertScale().convertToFloat();
		bool repeatingBias = tileMatMulOp.getRepeatingBias();
		bool aTranspose = tileMatMulOp.getATranspose();
		bool bTranspose = tileMatMulOp.getBTranspose();
		bool fullC = tileMatMulOp.getFullC();
		bool lowD = tileMatMulOp.getLowD();
		uint8_t weightA = tileMatMulOp.getWeightA();
		size_t dimIPaded = (dimI / dim + (dimI % dim != 0)) * dim;
		size_t dimJPaded = (dimJ / dim + (dimJ % dim != 0)) * dim;
		size_t dimKPaded = (dimK / dim + (dimK % dim != 0)) * dim;
		size_t maxSpadRows = BANK_NUM * bankRows / 2;
		size_t maxAccRows = accRows / 2;
		size_t tileI, tileJ, tileK;
		if (act == LAYERNORM || act == SOFTMAX) {
			tileI = 1;
			tileJ = dimJPaded / dim;
			tileK = 1;
		} else {
			tileI =
				dimIPaded / dim < dbMaxTileIJ ? dimIPaded / dim : dbMaxTileIJ;
			tileJ =
				dimJPaded / dim < dbMaxTileIJ ? dimJPaded / dim : dbMaxTileIJ;
			tileK = dimKPaded / dim < dbMaxTileK ? dimKPaded / dim : dbMaxTileK;
		}
		// 2026-05-25 Phase 3a — shape-aware tile growth.
		// Original ordering (J → I → K) caps tall-skinny shapes early because
		// the first dim grown consumes SPAD/acc budget. For dronet's
		// matmul_3136x32x27 we want I to grow first (I_max=196 vs J_max=2),
		// not J. For 16x128x576 we want K (K_max=36 vs J_max=8).
		// Strategy: each iteration, compute how many DIM units each axis
		// still has room to grow toward its dimension's max, pick the axis
		// with the largest remaining count and try to grow it. If the
		// constraint fails for the largest, fall through to the next.
		// Only one axis grows per iteration (vs the original's up-to-three)
		// so SPAD budget is allocated to the largest-need dim first.
		const size_t maxI = dimIPaded / dim;
		const size_t maxJ = dimJPaded / dim;
		const size_t maxK = dimKPaded / dim;
		auto canGrowI = [&]() {
			return tileI < maxI &&
				tiledMatmulTotalSpadRows(tileI + 1, tileJ, tileK) <=
				maxSpadRows &&
				tiledMatmulTotalAccRows(tileI + 1, tileJ) <= maxAccRows;
		};
		auto canGrowJ = [&]() {
			return tileJ < maxJ &&
				tiledMatmulTotalSpadRows(tileI, tileJ + 1, tileK) <=
				maxSpadRows &&
				tiledMatmulTotalAccRows(tileI, tileJ + 1) <= maxAccRows;
		};
		auto canGrowK = [&]() {
			return tileK < maxK &&
				tiledMatmulTotalSpadRows(tileI, tileJ, tileK + 1) <=
				maxSpadRows;
		};
		while (true) {
			// Remaining DIM-units that each axis could still grow toward its
			// max.
			const size_t remI = maxI > tileI ? maxI - tileI : 0;
			const size_t remJ = maxJ > tileJ ? maxJ - tileJ : 0;
			const size_t remK = maxK > tileK ? maxK - tileK : 0;
			if (remI == 0 && remJ == 0 && remK == 0)
				break;
			// Pick the axis with the largest remaining count and try it
			// first. Ties broken by the static priority I > J > K (matches the
			// canonical gemmini-rocc-tests preference: amortize MVIN-B across
			// the outer-M loop).
			bool grew = false;
			std::array<std::pair<size_t, int>, 3> order = {
				{{remI, 0}, {remJ, 1}, {remK, 2}}};
			std::sort(order.begin(), order.end(),
				[](const std::pair<size_t, int> &a,
					const std::pair<size_t, int> &b) {
					return a.first > b.first;
				});
			for (auto &p : order) {
				if (p.first == 0)
					continue;
				if (p.second == 0 && canGrowI()) {
					tileI++;
					grew = true;
					break;
				}
				if (p.second == 1 && canGrowJ()) {
					tileJ++;
					grew = true;
					break;
				}
				if (p.second == 2 && canGrowK()) {
					tileK++;
					grew = true;
					break;
				}
			}
			if (!grew)
				break;
		}
		if (useLoopWs && mxFormat < 0 && act != LAYERNORM && act != SOFTMAX) {
			const size_t sizeOfC = fullC ? sizeOfAccT : sizeOfElemT;
			const bool hasBias = !llvm::is_contained(dArrayType.getShape(), 0);
			std::tie(tileI, tileJ, tileK) = std::tuple_cat(pickLoopWsTile({dimI,
				dimJ, dimK, strideA * sizeOfElemT, strideB * sizeOfElemT,
				strideC * sizeOfC, sizeOfC, aTranspose, bTranspose, hasBias,
				tileMatMulOp->getParentOfType<scf::ForOp>() != nullptr}));
		}
		// 2026-05-24: tileI=1 hardcode REMOVED for experimentation.
		// Original comment (kept for context): "spTiledMatmulOs at tileI>1
		// hangs on FireSimGemminiAndOPUShuttleConfig for any matmul with
		// M > dim". Since May 16 we've landed: subspan-offset fix
		// (project_gemmini_subspan_offset_RESOLVED), multi-N-tile MVIN-D
		// OOB fix (project_gemmini_multi_n_tile_d_oob_fix), Zephyr
		// worker-stack bump to 4 MiB. Worth retrying tileI>1 to amortize
		// MVIN-B across the outer-M loop (canonical gemmini-rocc-tests
		// pattern). Falls back to tileI=1 if this re-introduces a hang.
		// tileI = 1;  // disabled

		// Shape-keyed tile override (opt-in, off by default). Reads
		// MERLIN_GEMMINI_TILE_OVERRIDE at compile time so tile triples
		// can be swept without rebuilding iree-compile.
		// Format: "M,N,K:I,J,K;M,N,K:I,J,K;..."
		// Bounds-checked against SPAD/acc budget; unmatched shapes use
		// the auto-grow result.
		if (const char *ovr = std::getenv("MERLIN_GEMMINI_TILE_OVERRIDE")) {
			std::string spec(ovr);
			size_t pos = 0;
			while (pos < spec.size()) {
				size_t entryEnd = spec.find(';', pos);
				if (entryEnd == std::string::npos)
					entryEnd = spec.size();
				std::string entry = spec.substr(pos, entryEnd - pos);
				pos = entryEnd + 1;
				size_t colon = entry.find(':');
				if (colon == std::string::npos)
					continue;
				size_t shM, shN, shK, ovI, ovJ, ovK;
				if (sscanf(entry.c_str(), "%zu,%zu,%zu:%zu,%zu,%zu", &shM, &shN,
						&shK, &ovI, &ovJ, &ovK) == 6) {
					// Match raw matmul dims (pre-padding). Use Kpadded
					// for K matching since IR sees padded.
					if (dimI == shM && dimJ == shN &&
						(dimK == shK || dimKPaded == shK)) {
						const size_t ovItry = std::min(ovI, maxI);
						const size_t ovJtry = std::min(ovJ, maxJ);
						const size_t ovKtry = std::min(ovK, maxK);
						if (tiledMatmulTotalSpadRows(ovItry, ovJtry, ovKtry) <=
								maxSpadRows &&
							tiledMatmulTotalAccRows(ovItry, ovJtry) <=
								maxAccRows) {
							tileI = ovItry;
							tileJ = ovJtry;
							tileK = ovKtry;
						}
					}
				}
			}
		}
		int dataflow = tileMatMulOp.getDataflow();

		// 2026-05-26 LOOP_WS gate (Opt#A — drop K-alignment requirement).
		// Pad propagation in tiledMatmulOuterLoopWs (paddingI/J/K computed
		// from dim*Padded - dim* at lines ~1271, then threaded into the
		// per-iteration CONFIG_BOUNDS rs1 field at lines ~1372-1374) is
		// already correct. libgemmini's loop_ws() (gemmini.cc:696-823)
		// applies `rows = DIM - (k == K-1 ? pad_K : 0)` on every MVIN-A/B
		// and COMPUTE — unaligned K is a first-class case. The canonical
		// chipyard tiled_matmul_ws_dronet_3136x32x27 test (K=27, padK=5)
		// runs in 28,800 cycles on the same FireSim Shuttle bitstream, so
		// the RTL path is healthy. The earlier "aligned-only" gate was a
		// conservative protection against the byte-vs-element stride bug
		// (fixed in v9); with Opt#0's i8-MVOUT fusion landed, LOOP_WS's
		// smaller MVOUT bandwidth wins on K-unaligned shapes that the
		// per-tile OS path used to handle (yolov8n's matmul_25600x16x27 at
		// 167M cycles was the headliner). fitsHalfSpad remains the only
		// structural gate (it tracks libgemmini's internal double-buffer
		// budget).
		// Opt#A2 retry — per-tile spad gate. tiledMatmulOuterLoopWs already
		// tiles I/J/K, so each LOOP_WS only consumes (tileI*tileK +
		// tileK*tileJ)*dim spad rows; old full-matrix gate forced
		// large-M shapes onto the slow OS path even when the inner
		// LOOP_WS budget fits fine.
		const size_t spadHalf = (BANK_NUM * bankRows) / 2;
		const size_t loopWsSpadRowsPerTile =
			(tileI * tileK + tileK * tileJ) * (size_t)dim;
		const bool fitsHalfSpad = loopWsSpadRowsPerTile <= spadHalf;
		// Opt#H probe (2026-05-27): TESTED, REVERTED. Gating small-K (≤48)
		// matmuls onto OS path moved yolov8n by ≤0.5% across all dispatches
		// (matmul_6400x32x32 LOOP_WS 114,595,966 vs OS 114,495,811 cycles —
		// 0.09% delta). The 8–17 cycles/MAC inefficiency for small-K is
		// NOT due to LOOP_WS vs OS path choice — it's intrinsic to the
		// large-M / small-K Gemmini matmul codegen (both paths). Real fix
		// requires per-LOOP_WS cycle profiling (MVIN/COMPUTE/MVOUT
		// breakdown) to identify whether DRAM bandwidth, command-queue
		// serialization, or SPAD-bank conflicts dominate.
		const bool useLoopWsActual = useLoopWs && fitsHalfSpad;

		if (useLoopWsActual) {
			// Phase 8: emit a single LOOP_WS sequence for the whole matmul
			// (~12 commands total: 5 configs + 6 LOOP_WS_* + flush) instead
			// of the per-tile MVIN/PRELOAD/COMPUTE/MVOUT expansion (~56
			// commands). Required to clear the GemminiTile.scala:446
			// backpressure assertion under MMIO command issue.
			//
			// 2026-05-17: prior session attempted to "fix dronet" by
			// switching this branch to force `dataflow=WS` and route
			// through the per-tile path — that broke mlp_wide
			// matmul_16x16x32 on FireSim (Zephyr misaligned-load fault
			// after [dc] o=2). Root cause of dronet hang turned out to
			// be a Zephyr 96 KiB stack overflow, NOT a matmul-path
			// issue. The bulk-LOOP_WS path here is correct and is what
			// mlp_wide × Gemmini × FireSim was validated against on
			// 2026-05-14 (hash 0xbb3076f6865e2266).
			//
			// Path B (2026-05-08): when MX format is enabled, route to
			// the spad-source LOOP_WS variant that pre-MVINs A/B and
			// uses LOOP_WS_CONFIG_SPAD_AB (funct=24) — that's the path
			// matmul_ws_mx_generic.c uses on mxGemmini and the only one
			// that propagates narrow_type correctly through the load FSM.
			if (mxFormat >= 0) {
				tiledMatmulOuterLoopWsSpad(dimI, dimJ, dimK, aArrayindexCastOp,
					bArrayindexCastOp, dArrayindexCastOp, cArrayindexCastOp,
					strideA, strideB, strideD, strideC, aScaleFactor,
					bScaleFactor, dScaleFactor, act, scale, repeatingBias,
					aTranspose, bTranspose, fullC, lowD, tileMatMulOp,
					rewriter);
			} else {
				tiledMatmulOuterLoopWs(dimI, dimJ, dimK, aArrayindexCastOp,
					bArrayindexCastOp, dArrayindexCastOp, cArrayindexCastOp,
					strideA, strideB, strideD, strideC, aScaleFactor,
					bScaleFactor, dScaleFactor, tileI, tileJ, tileK, act, scale,
					repeatingBias, aTranspose, bTranspose, fullC, lowD,
					tileMatMulOp, rewriter);
			}

			IntegerAttr flushAttr = rewriter.getI64IntegerAttr(0);
			Value flushValue = rewriter.create<arith::ConstantOp>(
				loc, rewriter.getI64Type(), flushAttr);
			rewriter.replaceOpWithNewOp<FlushIntrOp>(
				tileMatMulOp, flushValue, flushValue);
			insertFence(loc, rewriter);
			return success();
		}

		tiledMatmulOuter(dimI, dimJ, dimK, aArrayindexCastOp, bArrayindexCastOp,
			dArrayindexCastOp, cArrayindexCastOp, strideA, strideB, strideD,
			strideC, aScaleFactor, bScaleFactor, dScaleFactor, tileI, tileJ,
			tileK, act, scale, bertScale, repeatingBias, aTranspose, bTranspose,
			fullC, lowD, weightA, dataflow, tileMatMulOp, rewriter);

		insertFence(loc, rewriter);

		return success();
	};

  private:
	int64_t dim;
	int64_t addrLen;
	int64_t accRows;
	int64_t bankRows;
	size_t sizeOfElemT;
	size_t sizeOfAccT;
	// When true, force a single-block MVIN per j-tile (cols == dim) instead
	// of the default `blocks * dim` packed-row MVIN. The default lowering
	// emits `blocks = min(j, MAX_BYTES/(dim*1)) = 4` for j=4 / dim=16,
	// producing MVINs with cols=64. The mxGemmini-MMIO hardware
	// (RadianceGemminiOnlyConfig with MxFloat-typed datapath) only allocates
	// a 6-bit `num_cols` field in the MvinRs2 bundle (see
	// `chipyard/sims/vcs/.../LoadController.sv:220` — the generated SV
	// reads `cols = rs2[37:32]` regardless of what `mvin_cols_bits` Chisel
	// computes for that config). cols=64 truncates to 0, the load
	// controller's `bytes_to_read = cols * rows * elem_bits / 8` becomes 0,
	// and `LoadController.scala:191`'s "A single mvin instruction must
	// load more than 0 bytes" assertion fires deep into the dispatch.
	// Forcing blocks=1 makes every MVIN's cols stay at `dim` (=16, fits
	// in 6 bits) and matches the hand-coded reference kernel
	// `gemmini-rocc-tests/bareMetalC/matmul_ws_mx_generic.c:162` which
	// also uses `gemmini_extended_mvin(..., DIM, DIM)` per tile.
	bool clampSingleBlockMvin;

	// Phase 8: when true, replace the per-tile MVIN/PRELOAD/COMPUTE/MVOUT
	// expansion with a single LOOP_WS sequence. The hardware loops over
	// the tiles internally, dramatically reducing the host-side command
	// count (from ~56 to ~11 per 16x64x64 matmul) so the dispatch ELF
	// doesn't overrun gemmini's command queue under MMIO issue.
	// Reference kernel that emits the same sequence: `gemmini.h:390-398`
	// (tiled_matmul_loop_ws) and `gemmini-rocc-tests/.../tiled_matmul_ws.c`.
	bool useLoopWs;
	// MX format selector: -1 (Disabled), 0 (FP4), 1 (FP6_0), 2 (FP8_0),
	// 3 (FP6_1), 4 (FP8_1). When != -1 and useLoopWs is true, the
	// spad-source LOOP_WS path is used (gemmini_loop_ws_spad with
	// pre-MVINs, funct=24 LOOP_WS_CONFIG_SPAD_AB, skip mask 0x38, and
	// rs2[9]=spad_only=1) — that matches what the upstream
	// matmul_ws_mx_generic.c gold reference does on mxGemmini. The
	// vanilla DRAM-source LOOP_WS path (funct=10/11/12/13) is not used
	// for MX matmuls because it isn't wired for narrow_type=true in
	// LoopMatmul.scala (the load FSM request bundles don't carry
	// narrow_type), causing the loop_matmul_unroller_busy signal to
	// hang forever after issue.
	int64_t mxFormat;

	// Opt-in: when true, emit volatile stores of binding pointers + matmul
	// operand pointers (A/B/C/D) to fixed DRAM trace regions defined in
	// merlin_debug_addresses.h. Pairs with the runtime's
	// MERLIN_DISPATCH_DEBUG build. Default false; off in production.
	bool dispatchDebug;
};

class GemminiTileConvLowering : public ConvertOpToLLVMPattern<TileConvOp> {
	void gemminiLoopConvWs(int batchSize, int inDim, int inChannels,
		int outChannels, int outDim, int poolOutDim, int stride, int padding,
		int kernelDim, int kernelDilation, int poolSize, int poolStride,
		int poolPadding, int batches, int porows, int pocols, int pochs,
		int krows, int kcols, int kchs, int lpad, int rpad, int upad, int dpad,
		int plpad, int prpad, int pupad, int pdpad, int orows, int ocols,
		Value &weights, Value &output, Value &bias, Value &input, bool noBias,
		bool noPool, bool downsample, bool writ180, bool inputDilated, int act,
		bool transOutput1203, bool transWeight1203, bool transWeight0132,
		bool transInput3120, int maxPixelsPerRow, int inStride,
		int weightStride, int outStride, bool dw, TileConvOp &tileConvOp,
		ConversionPatternRewriter &rewriter) const {
		Location loc = tileConvOp.getLoc();
		// loopConvWsConfig1
		uint64_t rs1 = (uint64_t)outChannels << 48 |
			(uint64_t)inChannels << 32 | (uint64_t)inDim << 16 |
			(uint64_t)batchSize;
		// The hardware reads out_col_dim only to step the output address by row.
		uint64_t outPitch = outDim;
		if (noPool)
			outPitch = *getOutputRowPitchInPixels(
				cast<MemRefType>(tileConvOp.getOutput().getType()));
		uint64_t rs2 = (uint64_t)padding << 56 | (uint64_t)stride << 48 |
			outPitch << 32 | (uint64_t)poolOutDim << 16 | (uint64_t)outDim;
		TypedAttr rs1Attr = rewriter.getI64IntegerAttr(rs1);
		TypedAttr rs2Attr = rewriter.getI64IntegerAttr(rs2);
		Value rs1Value = rewriter.create<arith::ConstantOp>(loc, rs1Attr);
		Value rs2Value = rewriter.create<arith::ConstantOp>(loc, rs2Attr);
		rewriter.create<LoopConvWsConfig1IntrOp>(loc, rs1Value, rs2Value);
		// loopConvWsConfig2
		rs1 = (uint64_t)kernelDim << 48 | (uint64_t)poolOutDim << 32 |
			(uint64_t)poolSize << 16 | (uint64_t)poolStride << 8 |
			(uint64_t)poolPadding;
		rs2 = (uint64_t)batches << 48 | (uint64_t)porows << 32 |
			(uint64_t)pocols << 16 | (uint64_t)pochs;
		rs1Attr = rewriter.getI64IntegerAttr(rs1);
		rs2Attr = rewriter.getI64IntegerAttr(rs2);
		rs1Value = rewriter.create<arith::ConstantOp>(loc, rs1Attr);
		rs2Value = rewriter.create<arith::ConstantOp>(loc, rs2Attr);
		rewriter.create<LoopConvWsConfig2IntrOp>(loc, rs1Value, rs2Value);
		// loopConvWsConfig3
		rs1 = (uint64_t)krows << 48 | (uint64_t)kcols << 32 |
			(uint64_t)kchs << 16 | (uint64_t)lpad;
		rs2 = (uint64_t)rpad << 48 | (uint64_t)upad << 32 |
			(uint64_t)dpad << 24 | (uint64_t)plpad << 16 | (uint64_t)inDim;
		rs1Attr = rewriter.getI64IntegerAttr(rs1);
		rs2Attr = rewriter.getI64IntegerAttr(rs2);
		rs1Value = rewriter.create<arith::ConstantOp>(loc, rs1Attr);
		rs2Value = rewriter.create<arith::ConstantOp>(loc, rs2Attr);
		rewriter.create<LoopConvWsConfig3IntrOp>(loc, rs1Value, rs2Value);
		// loopConvWsconfig4
		rs1 = (uint64_t)orows << 48 | (uint64_t)prpad << 32 |
			(uint64_t)pupad << 21 | (uint64_t)pdpad << 10 |
			(uint64_t)kernelDilation;
		rs2 = (uint64_t)inStride << 48 | (uint64_t)weightStride << 32 |
			(uint64_t)outStride << 16 | (uint64_t)ocols;
		rs1Attr = rewriter.getI64IntegerAttr(rs1);
		rs2Attr = rewriter.getI64IntegerAttr(rs2);
		rs1Value = rewriter.create<arith::ConstantOp>(loc, rs1Attr);
		rs2Value = rewriter.create<arith::ConstantOp>(loc, rs2Attr);
		rewriter.create<LoopConvWsConfig4IntrOp>(loc, rs1Value, rs2Value);
		// loopConvWsconfig5
		rewriter.create<LoopConvWsConfig5IntrOp>(loc, weights, output);
		// loopConvWsconfig6
		rewriter.create<LoopConvWsConfig6IntrOp>(loc, bias, input);
		// loopConvWs
		const int aSpadId = 0;
		const int bSpadId = 0;
		rs1 = (uint64_t)aSpadId << 18 | (uint64_t)bSpadId << 16 |
			(uint64_t)maxPixelsPerRow << 8 | dw << 6 | transInput3120 << 5 |
			transWeight0132 << 4 | transWeight1203 << 3 | transOutput1203 << 2 |
			writ180 << 1 | noBias;
		rs2 = act << 3 | inputDilated << 2 | downsample << 1 | noPool;
		rs1Attr = rewriter.getI64IntegerAttr(rs1);
		rs2Attr = rewriter.getI64IntegerAttr(rs2);
		rs1Value = rewriter.create<arith::ConstantOp>(loc, rs1Attr);
		rs2Value = rewriter.create<arith::ConstantOp>(loc, rs2Attr);
		rewriter.create<LoopConvWsIntrOp>(loc, rs1Value, rs2Value);
	}

	void spTiledConv(int batchSize, int inRowDim, int inColDim, int inChannels,
		int outChannels, int outRowDim, int outColDim, int poolOutRowDim,
		int poolOutColDim, int stride, int padding, int kernelDim,
		int kernelDilation, int inStride, int weightStride, int outStride,
		int poolSize, int poolStride, int poolPadding, int batches, int porows,
		int pocols, int pochs, int krows, int kcols, int kchs, int lpad,
		int rpad, int upad, int dpad, int plpad, int prpad, int pupad,
		int pdpad, Value &input, Value &weights, Value &output, Value &bias,
		int act, acc_scale_t scale, bool wrot180, bool transOutput1203,
		bool transInput3120, bool transWeight1203, bool transWeight0132,
		bool noBias, bool noPool, bool downsample, bool inputDilated, bool dw,
		TileConvOp &tileConvOp, ConversionPatternRewriter &rewriter) const {

		Location loc = tileConvOp.getLoc();
		if (dw) {
			kchs = 1;
			pochs = 1;
		}

		const int orows = porows * poolStride + poolSize - 1 - pupad - pdpad;
		const int ocols = pocols * poolStride + poolSize - 1 - plpad - prpad;
		const int ochs = pochs;

		// Calculate image dimensions
		// Note: "irows" and "icols" includes padding
		const int dilatedKrows = krows + (kernelDilation - 1) * (krows - 1);
		const int dilatedKcols = kcols + (kernelDilation - 1) * (kcols - 1);
		int irows = orows * stride + dilatedKrows - 1;
		int icols = ocols * stride + dilatedKcols - 1;
		int irowsUnpadded = irows - upad - dpad;
		int icolsUnpadded = icols - lpad - rpad;

		const int ichs = kchs;

#define UNDILATED(x) ((inputDilated) ? (((x) + 1) / 2) : (x))

		if (inputDilated) {
			irowsUnpadded = (irowsUnpadded + 1) / 2;
			icolsUnpadded = (icolsUnpadded + 1) / 2;

			irows = irowsUnpadded + UNDILATED(upad) + UNDILATED(dpad);
			icols = icolsUnpadded + UNDILATED(lpad) + UNDILATED(rpad);
		}

#ifdef HAS_FIRST_LAYER_OPTIMIZATIONS
		const bool transposed = transOutput1203 || transInput3120 ||
			transWeight1203 || transWeight0132;
		int maxPixelsPerRow = transposed || wrot180 || downsample ||
				inputDilated || kernelDilation > 1 || ichs > dim
			? 1
			: dim / ichs;
		if (maxPixelsPerRow > kcols)
			maxPixelsPerRow = kcols;
#else
		const int maxPixelsPerRow = 1;
#endif
		// Calculate spad address offsets
		const int outChannelsPerBank = ochs / dim + (ochs % dim != 0);
		const int inChannelsPerBank = kchs / dim + (kchs % dim != 0);
		const int bRows = transWeight0132
			? inChannelsPerBank * kcols * krows * ochs
			: outChannelsPerBank * kcols * krows * kchs;

		static uint32_t dSpAddrRow = 0;
		static uint32_t cSpAddrRow = 0;

		const uint32_t aSpAddrStart = 0;
		const uint32_t bSpAddrStart = BANK_NUM * bankRows - bRows;
		const uint32_t dSpAddrStart = (1 << (addrLen - 1)) + dSpAddrRow;
		const uint32_t cSpAddrStart = (3 << (addrLen - 2)) + cSpAddrRow;

		if (bias != 0) {
			dSpAddrRow = (dSpAddrRow + accRows / 2) % accRows;
		}

		if (output != 0) {
			cSpAddrRow = (cSpAddrRow + accRows / 2) % accRows;
		}
		if (inRowDim == inColDim && outRowDim == outColDim &&
			poolOutRowDim == poolOutColDim) {
			gemminiLoopConvWs(batchSize, inRowDim, inChannels, outChannels,
				outRowDim, poolOutRowDim, stride, padding, kernelDim,
				kernelDilation, poolSize, poolStride, poolPadding, batches,
				porows, pocols, pochs, krows, kcols, kchs, lpad, rpad, upad,
				dpad, plpad, prpad, pupad, pdpad, orows, ocols, weights, output,
				bias, input, noBias, noPool, downsample, wrot180, inputDilated,
				act, transOutput1203, transWeight1203, transWeight0132,
				transInput3120, maxPixelsPerRow, inStride, weightStride,
				outStride, dw, tileConvOp, rewriter);
			return;
		}
		if (!noPool) {
			llvm::outs()
				<< "Pooling with rectangular convolutions is currently not "
				   "supported.\n";
			return;
		}
		// Only rectangular convolutions will use the following C code
		// mvin bias
		const size_t maxBlockLen = MAX_BYTES / (dim * 1);
		const size_t maxBlockLenAcc = MAX_BYTES / (dim * 4);
		if (bias != NULL) {
			// TODO(2026-05-27, Opt#E dormant): the bias MVIN loop here mirrors
			// libgemmini's structure but may have redundant inner iterations
			// for the common single-channel-block case. Audit if native
			// tile_conv is revived (task #90).
			const int maxOchsPerMvin = ochs < (int)(maxBlockLenAcc * dim)
				? ochs
				: maxBlockLenAcc * dim;
			Value zeroValue = rewriter.create<arith::ConstantOp>(
				loc, rewriter.getI64IntegerAttr(0));
			rewriter.create<ConfigLdOp>(loc, zeroValue,
				llvm::APFloat((float)MVIN_SCALE_IDENTITY), false, 2,
				batches * orows * ocols);
			for (int b = 0; b < batches; b++)
				for (int orow = 0; orow < orows; orow++)
					for (int ocol = 0; ocol < ocols; ocol += dim) {
						const int I = ocols - ocol > dim ? dim : ocols - ocol;
						for (int och = 0; och < ochs; och += maxOchsPerMvin) {
							const int J = ochs - och > maxOchsPerMvin
								? maxOchsPerMvin
								: ochs - och;
							const uint32_t dSpAddr = dSpAddrStart +
								(och / dim) * batches * orows * ocols +
								b * orows * ocols + orow * ocols + ocol;
							if (noBias) {
								gemminiMvinOffset<Mvin3IntrOp>(zeroValue,
									0 * sizeOfAccT, dSpAddr, J, I, addrLen,
									rewriter);
							} else {
								gemminiMvinOffset<Mvin3IntrOp>(bias,
									och * sizeOfAccT, dSpAddr, J, I, addrLen,
									rewriter);
							}
						}
					}
		}
		// mvin input
		if (input != NULL) {
			int maxChsPerMvin =
				ichs < (int)(maxBlockLen * dim) ? ichs : maxBlockLen * dim;
			if (transInput3120) {
				maxChsPerMvin = batches < (int)(maxBlockLen * dim)
					? batches
					: maxBlockLen * dim;
			}
			const int dramStride = transInput3120 ? batchSize * sizeOfElemT
												  : inChannels * sizeOfElemT;
			const int spadStride = transInput3120
				? ichs * (irows >> downsample) * (icols >> downsample)
				: batches * (irows >> downsample) * (icols >> downsample);
			Value strideValue = rewriter.create<arith::ConstantOp>(
				loc, rewriter.getI64IntegerAttr(dramStride << downsample));
			rewriter.create<ConfigLdOp>(loc, strideValue,
				llvm::APFloat((float)MVIN_SCALE_IDENTITY), false, 0, spadStride,
				maxPixelsPerRow);
			const int b_it = transInput3120 ? maxChsPerMvin : 1;
			const int ich_it = transInput3120 ? 1 : maxChsPerMvin;
			for (int b = 0; b < batches; b += b_it)
				for (int irow = -UNDILATED(upad);
					 irow < irowsUnpadded + UNDILATED(dpad);
					 irow += 1 + downsample) {
					const int irowPadded = irow + UNDILATED(upad);
					for (int icol = -UNDILATED(lpad);
						 icol < icolsUnpadded + UNDILATED(rpad);) {
						// TODO(2026-05-27, Opt#E dormant): edge-of-image MVINs
						// may overlap when (upad + lpad + dilation) push the
						// input column outside the unpadded range. Profile in
						// the tile_conv revival pass (task #90).
						int I = icolsUnpadded - icol > (dim << downsample)
							? (dim << downsample)
							: icolsUnpadded - icol;
						if (icol < 0) {
							I = -icol > dim ? dim : -icol;
						} else if (icol >= icolsUnpadded) {
							I = icolsUnpadded + UNDILATED(rpad) - icol > dim
								? dim
								: icolsUnpadded + UNDILATED(rpad) - icol;
						}
						const int icolPadded = icol + UNDILATED(lpad);
						for (int ich = 0; ich < ichs; ich += ich_it) {
							int K = ichs - ich > maxChsPerMvin ? maxChsPerMvin
															   : ichs - ich;
							if (transInput3120) {
								K = batches - b > maxChsPerMvin ? maxChsPerMvin
																: batches - b;
							}
#define DS(x) ((x) >> (downsample))
							uint32_t aSpAddr = aSpAddrStart +
								(ich / dim) * batches * DS(irows) * DS(icols) +
								b * DS(irows) * DS(icols) +
								DS(irowPadded) * DS(icols) + DS(icolPadded);
							if (transInput3120) {
								aSpAddr = aSpAddrStart +
									(b / dim) * ichs * DS(irows) * DS(icols) +
									ich * DS(irows) * DS(icols) +
									DS(irowPadded) * DS(icols) + DS(icolPadded);
							}
							const bool is_zeros = irow < 0 ||
								irow >= irowsUnpadded || icol < 0 ||
								icol >= icolsUnpadded;
							size_t offset = (b * inRowDim * inColDim +
												irow * inColDim + icol) *
									inStride +
								ich;
							Value memAddr = input;
							if (is_zeros) {
								memAddr = rewriter.create<arith::ConstantOp>(
									loc, rewriter.getI64IntegerAttr(0));
								offset = 0;
							} else if (transInput3120) {
								offset = (ich * inRowDim * inColDim +
											 irow * inColDim + icol) *
										batchSize +
									b;
							}
							gemminiMvinOffset(memAddr, offset * sizeOfElemT,
								aSpAddr, K, I >> downsample, addrLen, rewriter);
						}
						icol += I;
					}
				}
		}
		// mvin weights
		if (weights != NULL) {
			int max_chs_per_mvin =
				ochs < (int)(maxBlockLen * dim) ? ochs : maxBlockLen * dim;
			if (transWeight0132) {
				max_chs_per_mvin =
					kchs < (int)(maxBlockLen * dim) ? kchs : maxBlockLen * dim;
			}
			size_t dramStride = weightStride * sizeOfElemT;
			if (dw) {
				dramStride = sizeOfElemT;
			} else if (transWeight1203) {
				dramStride = kernelDim * kernelDim * outChannels * sizeOfElemT;
			} else if (transWeight0132) {
				dramStride = inChannels * sizeOfElemT;
			}
			const size_t spadBlockStride =
				transWeight0132 ? krows * kcols * ochs : krows * kcols * kchs;
			Value dramStrideValue = rewriter.create<arith::ConstantOp>(
				loc, rewriter.getI64IntegerAttr(dramStride));
			rewriter.create<ConfigLdOp>(loc, dramStrideValue,
				llvm::APFloat((float)MVIN_SCALE_IDENTITY), false, 1,
				spadBlockStride);

			const size_t och_it = transWeight0132 ? dim : max_chs_per_mvin;
			const size_t kch_it = transWeight0132 ? max_chs_per_mvin : dim;
			for (int och = 0; och < ochs; och += och_it) {
				for (int krow = 0; krow < krows; krow++)
					for (int kcol = 0; kcol < kcols; kcol++)
						for (int kch = 0; kch < kchs; kch += kch_it) {
							int K = kchs - kch > dim ? dim : kchs - kch;
							int J = ochs - och > max_chs_per_mvin
								? max_chs_per_mvin
								: ochs - och;
							if (transWeight0132) {
								K = ochs - och > dim ? dim : ochs - och;
								J = kchs - kch > max_chs_per_mvin
									? max_chs_per_mvin
									: kchs - kch;
							}
							uint32_t bSpAddr = bSpAddrStart +
								(och / dim) * krows * kcols * kchs +
								krow * kcols * kchs + kcol * kchs + kch;
							if (transWeight0132) {
								bSpAddr = bSpAddrStart +
									(kch / dim) * krows * kcols * ochs +
									krow * kcols * ochs + kcol * ochs + och;
							}
							size_t offset = (krow * kernelDim * inChannels +
												kcol * inChannels + kch) *
									weightStride +
								och;
							if (dw) {
								offset = krow * kernelDim + kcol;
							} else if (transWeight1203) {
								offset = (kch * kernelDim * kernelDim +
											 krow * kernelDim + kcol) *
										outChannels +
									och;
							} else if (transWeight0132) {
								offset = (krow * kernelDim * outChannels +
											 kcol * outChannels + och) *
										inChannels +
									kch;
							}
							gemminiMvinOffset<Mvin2IntrOp>(weights,
								offset * sizeOfElemT, bSpAddr, J, K, addrLen,
								rewriter);
						}
			}
		}
		// Compute
		{
			const int b_it = transInput3120 ? dim : 1;
			const int ocol_it = transInput3120 ? 1 : (dim << inputDilated);
			if (transInput3120) {
				rewriter.create<ConfigExOp>(loc,
					/*dataflow = */ OUTPUT_STATIONARY,
					/*act = */ 0, /*shift = */ 0,
					/*scale = */ llvm::APFloat((float)0),
					/*cStride = */ orows * ocols,
					/*aStride = */ irows * icols,
					/*aTranspose = */ 0, /*bTranspose*/ 0,
					/*setOnlyStrides = */ true);
			}
			for (int och = 0; och < ochs; och += dim) {
				for (int krow = 0; krow < krows; krow++) {
					for (int kcol = 0; kcol < kcols; kcol += maxPixelsPerRow) {
						for (int kch = 0; kch < kchs; kch += dim) {
							bool newWeights = true;
							for (int b = 0; b < batches; b += b_it) {
								for (int orow = 0; orow < orows; orow++) {
									// Skip some kernel rows due to
									// input-dilation
									if (inputDilated &&
										((krow * kernelDilation +
											 orow * stride - upad) %
												2 !=
											0)) {
										continue;
									}
									for (int ocol = 0; ocol < ocols;) {
										// Skip some cols dimensions due to
										// input-dilation
										if (inputDilated &&
											((kcol + ocol * stride - lpad) %
													2 !=
												0)) {
											ocol++;
											continue;
										}
										int irow = orow * stride +
											krow * kernelDilation;
										int icol = ocol * stride +
											kcol * kernelDilation;
										if (inputDilated) {
											irow = (irow + 1) / 2;
											icol = (icol + 1) / 2;
										}
										const int pixels =
											kcols - kcol > maxPixelsPerRow
											? maxPixelsPerRow
											: kcols - kcol;
										const uint32_t cSpAddr = cSpAddrStart +
											(och / dim) * batches * orows *
												ocols +
											b * orows * ocols + orow * ocols +
											ocol;
										// Over here, construct a new matrix
										//
										// Let us assume that we only ever
										// operate on one pixel in one row.
										// Thus, krows == kcols == 1
										//
										// Then, for every set of I, J, and K
										// values
										//     - I = ocols
										//     - J = ochs
										//     - K = kchs
										int I = UNDILATED(
											ocols - ocol > (dim << inputDilated)
												? (dim << inputDilated)
												: ocols - ocol);
										const int J =
											ochs - och > dim ? dim : ochs - och;
										const int K = pixels *
											(kchs - kch > dim ? dim
															  : kchs - kch);
										if (transInput3120) {
											I = batches - b > dim ? dim
																  : batches - b;
										}
										uint32_t aSpAddr = aSpAddrStart +
											(kch / dim) * batches * DS(irows) *
												DS(icols) +
											b * DS(irows) * DS(icols) +
											DS(irow) * DS(icols) + DS(icol);
										if (transInput3120) {
											aSpAddr = aSpAddrStart +
												(b / dim) * kchs * DS(irows) *
													DS(icols) +
												kch * DS(irows) * DS(icols) +
												DS(irow) * DS(icols) + DS(icol);
										}
										const int krow_ =
											wrot180 ? krows - krow - 1 : krow;
										const int kcol_ =
											wrot180 ? kcols - kcol - 1 : kcol;
										uint32_t bSpAddr = bSpAddrStart +
											(och / dim) * krows * kcols * kchs +
											krow_ * kcols * kchs +
											kcol_ * kchs + kch;
										if (transWeight0132) {
											bSpAddr = bSpAddrStart +
												(kch / dim) * krows * kcols *
													ochs +
												krow_ * kcols * ochs +
												kcol_ * ochs + och;
										}
										const uint32_t perSpAddr =
											newWeights ? bSpAddr : GARBAGE_ADDR;

										Value garbageAddrOp =
											rewriter.create<arith::ConstantOp>(
												loc,
												rewriter.getI64IntegerAttr(
													GARBAGE_ADDR));
										Value iOp =
											rewriter.create<arith::ConstantOp>(
												loc,
												rewriter.getI64IntegerAttr(I));
										Value jOp =
											rewriter.create<arith::ConstantOp>(
												loc,
												rewriter.getI64IntegerAttr(J));
										Value kOp =
											rewriter.create<arith::ConstantOp>(
												loc,
												rewriter.getI64IntegerAttr(K));
										Value perSpAddrOp =
											rewriter.create<arith::ConstantOp>(
												loc,
												rewriter.getI64IntegerAttr(
													perSpAddr));
										Value aSpAddrOp =
											rewriter.create<arith::ConstantOp>(
												loc,
												rewriter.getI64IntegerAttr(
													aSpAddr));
										Value cSpAddrOp =
											rewriter.create<arith::ConstantOp>(
												loc,
												rewriter.getI64IntegerAttr(
													cSpAddr));

										rewriter.create<PreloadOp>(loc,
											perSpAddrOp, cSpAddrOp, kOp, jOp,
											iOp, jOp);
										if (newWeights) {
											rewriter.create<ComputePreloadedOp>(
												loc, aSpAddrOp, garbageAddrOp,
												iOp, kOp, iOp, jOp);
										} else {
											rewriter
												.create<ComputeAccumulatedOp>(
													loc, aSpAddrOp,
													garbageAddrOp, iOp, kOp,
													iOp, jOp);
										}
										ocol += ocol_it;
										newWeights = false;
									}
								}
							}
						}
					}
				}
			}
		}
#undef DS
#undef UNDILATED
		// mvout output
		if (output != NULL) {
			if (noPool) {
				for (int b = 0; b < batches; b++)
					for (int orow = 0; orow < orows; orow++)
						for (int ocol = 0; ocol < ocols; ocol += dim) {
							const int I =
								ocols - ocol > dim ? dim : ocols - ocol;
							for (int och = 0; och < ochs; och += dim) {
								const int J =
									ochs - och > dim ? dim : ochs - och;
								const uint32_t cSpAddr = cSpAddrStart +
									(och / dim) * batches * orows * ocols +
									b * orows * ocols + orow * ocols + ocol;
								size_t outOffset =
									(b * outRowDim * outColDim +
										orow * outColDim + ocol) *
										outStride +
									och;
								if (transOutput1203) {
									outOffset = (orow * outColDim * batchSize +
													ocol * batchSize + b) *
											outChannels +
										och;
								}
								gemminiMvoutOffset(output,
									outOffset * sizeOfElemT, cSpAddr, J, I,
									addrLen, rewriter);
							}
						}
			} else {
				printf("Pooling with rectangular convolutions is currently not "
					   "supported.\n");
				exit(1);
			}
		}
	}

	void tiledConv(int batchSize, int inRowDim, int inColDim, int inChannels,
		int outChannels, int outRowDim, int outColDim, int stride,
		int inputDilation, int kernelDilation, int padding, int kernelDim,
		int inStride, int weightStride, int outStride, bool wrot180,
		bool transOutput1203, bool transInput3120, bool transWeight1203,
		bool transWeight0132, int batches, int porows, int pocols, int pochs,
		int krows, int kcols, int kchs, const Value &input,
		const Value &weights, const Value &bias, Value &output, int act,
		acc_scale_t scale, int poolSize, int poolStride, int poolPadding,
		TileConvOp &tileConvOp, ConversionPatternRewriter &rewriter) const {
		bool noBias = false;
		bool noPool = poolStride == 0;
		if (noPool) {
			poolSize = 1;
			poolStride = 1;
			poolPadding = 0;
		}
		const bool downsample = stride == 2 && kernelDim == 1 &&
			inRowDim % 2 == 0 && inColDim % 2 == 0 && padding == 0 && noPool &&
			inputDilation == 1 && !transInput3120;
		const int inputDilated = inputDilation == 2;
		int64_t stDramStride = transOutput1203
			? batchSize * outChannels * sizeOfElemT
			: outChannels * sizeOfElemT;
		Location loc = tileConvOp.getLoc();
		Value strideValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(stDramStride));
		rewriter.create<ConfigStOp>(
			loc, strideValue, act, llvm::APFloat(scale));
		rewriter.create<ConfigExOp>(loc, /*dataflow = */ WEIGHT_STATIONARY,
			/*act = */ 0, /*shift = */ 0,
			/*scale = */ llvm::APFloat((float)0), /*cStride = */ inputDilation,
			/*aStride = */ stride >> downsample,
			/*aTranspose = */ transInput3120, /*bTranspose*/ transWeight0132,
			/*setOnlyStrides = */ false);
		const int poolOutRowDim =
			(outRowDim + 2 * poolPadding - poolSize) / poolStride + 1;
		const int poolOutColDim =
			(outColDim + 2 * poolPadding - poolSize) / poolStride + 1;
		const int dilatedInRowDim =
			inRowDim + (inputDilation - 1) * (inRowDim - 1);
		const int dilatedInColDim =
			inColDim + (inputDilation - 1) * (inColDim - 1);

		int porowEnd = poolOutRowDim;
		const int64_t outputRowPitch = *getOutputRowPitchInPixels(
			cast<MemRefType>(tileConvOp.getOutput().getType()));

		for (int b = 0; b < batchSize; b += batches) {
			for (int porow = 0; porow < porowEnd; porow += porows) {
				const int orow = porow * poolStride - poolPadding;
				for (int pocol = 0; pocol < poolOutColDim; pocol += pocols) {
					const int ocol = pocol * poolStride - poolPadding;
					for (int poch = 0; poch < outChannels; poch += pochs) {
						for (int krow = 0; krow < kernelDim; krow += krows) {
							const int orow_floored = orow < 0 ? 0 : orow;

							int irow = orow_floored * stride +
								krow * kernelDilation - padding;
							for (int kcol = 0; kcol < kernelDim;
								 kcol += kcols) {
								const int ocol_floored = ocol < 0 ? 0 : ocol;
								int icol = ocol_floored * stride +
									kcol * kernelDilation - padding;

								for (int kch = 0; kch < inChannels;
									 kch += kchs) {
									TypedAttr offsetAttr =
										rewriter.getI64IntegerAttr(
											((b * poolOutRowDim *
													 poolOutColDim +
												 porow * outputRowPitch +
												 pocol) *
													outChannels +
												poch) *
											sizeOfElemT);
									Value offsetValue =
										rewriter.create<arith::ConstantOp>(
											loc, offsetAttr);
									Value out = rewriter.create<arith::AddIOp>(
										tileConvOp.getLoc(),
										rewriter.getI64Type(), output,
										offsetValue);
									if (transOutput1203) {
										offsetAttr = rewriter.getI64IntegerAttr(
											((porow * poolOutColDim *
													 batchSize +
												 pocol * batchSize + b) *
													outChannels +
												poch) *
											sizeOfElemT);
										offsetValue =
											rewriter.create<arith::ConstantOp>(
												loc, offsetAttr);
										out = rewriter.create<arith::AddIOp>(
											tileConvOp.getLoc(),
											rewriter.getI64Type(), output,
											offsetValue);
									}

									if (krow + krows < kernelDim ||
										kcol + kcols < kernelDim ||
										kch + kchs < inChannels) {
										out =
											rewriter.create<arith::ConstantOp>(
												tileConvOp.getLoc(),
												rewriter.getI64IntegerAttr(0));
									}
									Value pochValue =
										rewriter.create<arith::ConstantOp>(
											tileConvOp.getLoc(),
											rewriter.getI64IntegerAttr(
												poch * sizeOfAccT));
									Value bias_ =
										rewriter.create<arith::AddIOp>(
											tileConvOp.getLoc(),
											rewriter.getI64Type(), bias,
											pochValue);
									if (krow > 0 || kcol > 0 || kch > 0) {
										bias_ =
											rewriter.create<arith::ConstantOp>(
												tileConvOp.getLoc(),
												rewriter.getI64IntegerAttr(0));
									}

									const int batches_ = batchSize - b > batches
										? batches
										: batchSize - b;
									const int porows_ =
										poolOutRowDim - porow > porows
										? porows
										: poolOutRowDim - porow;
									const int pocols_ =
										poolOutColDim - pocol > pocols
										? pocols
										: poolOutColDim - pocol;
									const int pochs_ =
										outChannels - poch > pochs
										? pochs
										: outChannels - poch;
									const int krows_ = kernelDim - krow > krows
										? krows
										: kernelDim - krow;
									const int kcols_ = kernelDim - kcol > kcols
										? kcols
										: kernelDim - kcol;
									const int kchs_ = inChannels - kch > kchs
										? kchs
										: inChannels - kch;

									const int ocols_ =
										pocols_ * poolStride + poolSize - 1;
									const int orows_ =
										porows_ * poolStride + poolSize - 1;

									const int plpad = ocol < 0 ? -ocol : 0;
									const int prpad = ocol + ocols_ > outColDim
										? ocol + ocols_ - outColDim
										: 0;
									const int pupad = orow < 0 ? -orow : 0;
									const int pdpad = orow + orows_ > outRowDim
										? orow + orows_ - outRowDim
										: 0;

									const int dilatedKrows_ = krows_ +
										(kernelDilation - 1) * (krows_ - 1);
									const int dilatedKcols_ = kcols_ +
										(kernelDilation - 1) * (kcols_ - 1);

									const int icols_ =
										(ocols_ - plpad - prpad) * stride +
										dilatedKcols_ - 1;
									const int irows_ =
										(orows_ - pupad - pdpad) * stride +
										dilatedKrows_ - 1;

									int lpad = icol < 0 ? -icol : 0;
									int rpad = icol + icols_ > dilatedInColDim
										? icol + icols_ - dilatedInColDim
										: 0;
									int upad = irow < 0 ? -irow : 0;
									int dpad = irow + irows_ > dilatedInRowDim
										? irow + irows_ - dilatedInRowDim
										: 0;

									if (inputDilated) {
										lpad += lpad == 0 && icol % 2 != 0;
										rpad += rpad == 0 &&
											(icol + icols_) % 2 != 1;
										upad += upad == 0 && irow % 2 != 0;
										dpad += dpad == 0 &&
											(irow + irows_) % 2 != 1;
									}

									int krow_ = krow;
									int kcol_ = kcol;
									if (wrot180) {
										krow_ = kernelDim - krow - krows_;
										kcol_ = kernelDim - kcol - kcols_;
									}
									offsetAttr = rewriter.getI64IntegerAttr(
										((krow_ * kernelDim * inChannels +
											 kcol_ * inChannels + kch) *
												outChannels +
											poch) *
										sizeOfElemT);
									offsetValue =
										rewriter.create<arith::ConstantOp>(
											tileConvOp.getLoc(), offsetAttr);
									Value weightsSlice =
										rewriter.create<arith::AddIOp>(
											tileConvOp.getLoc(),
											rewriter.getI64Type(), weights,
											offsetValue);
									if (transWeight1203) {
										offsetAttr = rewriter.getI64IntegerAttr(
											((kch * kernelDim * kernelDim +
												 krow_ * kernelDim + kcol_) *
													outChannels +
												poch) *
											sizeOfElemT);
										offsetValue =
											rewriter.create<arith::ConstantOp>(
												tileConvOp.getLoc(),
												offsetAttr);
										weightsSlice =
											rewriter.create<arith::AddIOp>(
												tileConvOp.getLoc(),
												rewriter.getI64Type(), weights,
												offsetValue);
									} else if (transWeight0132) {
										offsetAttr = rewriter.getI64IntegerAttr(
											((krow_ * kernelDim * outChannels +
												 kcol_ * outChannels + poch) *
													inChannels +
												kch) *
											sizeOfElemT);
										offsetValue =
											rewriter.create<arith::ConstantOp>(
												tileConvOp.getLoc(),
												offsetAttr);
										weightsSlice =
											rewriter.create<arith::AddIOp>(
												tileConvOp.getLoc(),
												rewriter.getI64Type(), weights,
												offsetValue);
									}
									offsetAttr = rewriter.getI64IntegerAttr(
										((b * inRowDim * inColDim +
											 ((irow + upad) >> inputDilated) *
												 inColDim +
											 ((icol + lpad) >> inputDilated)) *
												inChannels +
											kch) *
										sizeOfElemT);
									offsetValue =
										rewriter.create<arith::ConstantOp>(
											tileConvOp.getLoc(), offsetAttr);
									Value in = rewriter.create<arith::AddIOp>(
										tileConvOp.getLoc(),
										rewriter.getI64Type(), input,
										offsetValue);
									if (transInput3120) {
										offsetAttr = rewriter.getI64IntegerAttr(
											((kch * inRowDim * inColDim +
												 ((irow + upad) >>
													 inputDilated) *
													 inColDim +
												 ((icol + lpad) >>
													 inputDilated)) *
													batchSize +
												b) *
											sizeOfElemT);
										in = rewriter.create<arith::AddIOp>(
											tileConvOp.getLoc(),
											rewriter.getI64Type(), input,
											offsetValue);
									}

									spTiledConv(batchSize, inRowDim, inColDim,
										inChannels, outChannels, outRowDim,
										outColDim, poolOutRowDim, poolOutColDim,
										stride, padding, kernelDim,
										kernelDilation, inStride, weightStride,
										outStride, poolSize, poolStride,
										poolPadding, batches_, porows_, pocols_,
										pochs_, krows_, kcols_, kchs_, lpad,
										rpad, upad, dpad, plpad, prpad, pupad,
										pdpad, in, weightsSlice, out, bias_,
										act, scale, wrot180, transOutput1203,
										transInput3120, transWeight1203,
										transWeight0132, noBias, noPool,
										downsample, inputDilated, false,
										tileConvOp, rewriter);
								}
							}
						}
					}
				}
			}
		}
		IntegerAttr flushAttr = rewriter.getI64IntegerAttr(0);
		Value flushValue = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64Type(), flushAttr);
		rewriter.replaceOpWithNewOp<FlushIntrOp>(
			tileConvOp, flushValue, flushValue);
	}

	struct ConvShape {
		int out, outChannels, inChannels, stride, kernel;
	};
	struct ConvTile {
		int rows, cols, outChannels, inChannels;
	};

	double loopConvCycles(const ConvShape &conv, const ConvTile &tile) const {
		const int line = 64, area = conv.kernel * conv.kernel;
		auto blocks = [&](int size) { return (double)llvm::divideCeil(size, dim); };
		auto lines = [&](int bytes) { return (double)llvm::divideCeil(bytes, line); };
		// A block of fewer than 8 rows takes as long as one of 8.
		auto blockRows = [&](int cols) {
			double rows = 0;
			for (int x = 0; x < cols; x += dim)
				rows += std::max<int64_t>(8, std::min<int64_t>(dim, cols - x));
			return rows;
		};
		double cycles = 0, lastCompute = 0, lastStore = 0;
		for (int r = 0; r < conv.out; r += tile.rows)
			for (int c = 0; c < conv.out; c += tile.cols)
				for (int f = 0; f < conv.outChannels; f += tile.outChannels)
					for (int k = 0; k < conv.inChannels; k += tile.inChannels) {
						const int rows = std::min(tile.rows, conv.out - r);
						const int cols = std::min(tile.cols, conv.out - c);
						const int filters =
							std::min(tile.outChannels, conv.outChannels - f);
						const int depth =
							std::min(tile.inChannels, conv.inChannels - k);
						const double pixels =
							(double)(rows * conv.stride + conv.kernel - 1) *
							(cols * conv.stride + conv.kernel - 1);
						const double weights = (double)area * depth;
						double loads =
							kLoadRequestCycles *
							(pixels * lines(depth) + weights * lines(filters));
						if (depth < conv.inChannels)
							loads += kPartialRowCycles * pixels;
						if (filters < conv.outChannels)
							loads += kPartialRowCycles * weights;
						// Gemmini loads a tile while it computes the previous one.
						cycles += std::max({lastCompute, loads, lastStore});
						lastCompute = kTileStartCycles +
							rows * blockRows(cols) * area * blocks(filters) *
								blocks(depth);
						lastStore = k + depth == conv.inChannels
							? kStoreRequestCycles * rows * cols * lines(filters)
							: 0;
					}
		return cycles + lastCompute + lastStore;
	}

	std::optional<ConvTile> pickConvTile(const ConvShape &conv) const {
		auto evenSizes = [](int size, int unit) {
			SmallVector<int> sizes;
			const int units = llvm::divideCeil(size, unit);
			for (int parts = 1; parts <= units; ++parts) {
				int part = std::min<int>(
					size, llvm::divideCeil(units, parts) * unit);
				if (sizes.empty() || part != sizes.back())
					sizes.push_back(part);
			}
			return sizes;
		};
		auto rowsUsed = [&](bool acc, const ConvTile &tile) {
			return tiledConvTotalSpadRows(acc, conv.stride, 1, 1, false, false,
				false, 1, tile.rows, tile.cols, tile.outChannels, conv.kernel,
				conv.kernel, tile.inChannels, 1, 1);
		};
		std::optional<ConvTile> best;
		double bestCycles = 0;
		for (int rows : evenSizes(conv.out, 1))
			for (int cols : evenSizes(conv.out, 1))
				for (int filters : evenSizes(conv.outChannels, dim))
					for (int depth : evenSizes(conv.inChannels, dim)) {
						ConvTile tile{rows, cols, filters, depth};
						if (rowsUsed(true, tile) > accRows / 2 ||
							rowsUsed(false, tile) > BANK_NUM * bankRows / 2)
							continue;
						const double cycles = loopConvCycles(conv, tile);
						if (!best || cycles < bestCycles) {
							best = tile;
							bestCycles = cycles;
						}
					}
		return best;
	}

	int tiledConvTotalSpadRows(bool acc, int stride, int inputDilation,
		int kernelDilation, bool downsample, bool transWeight0132,
		bool transInput3120, int batches, int porows, int pocols, int ochs,
		int krows, int kcols, int kchs, int poolSize, int poolStride) const {

		const int orows = porows * poolStride + poolSize - 1;
		const int ocols = pocols * poolStride + poolSize - 1;

		const int krowsDilated = krows + (kernelDilation - 1) * (krows - 1);
		const int kcolsDilated = kcols + (kernelDilation - 1) * (kcols - 1);

		int irows = orows * stride + krowsDilated - 1;
		int icols = ocols * stride + kcolsDilated - 1;
		const int ichs = kchs;

		irows = irows / inputDilation + (irows % inputDilation != 0);
		icols = icols / inputDilation + (icols % inputDilation != 0);

		const int inChannelsPerBank = ichs / dim + (ichs % dim != 0);
		const int outChannelsPerBank = ochs / dim + (ochs % dim != 0);
		const int batchesPerBank = batches / dim + (batches % dim != 0);

		const int aRows = transInput3120
			? (batchesPerBank * ichs * (irows >> downsample) *
				  (icols >> downsample))
			: (inChannelsPerBank * batches * (irows >> downsample) *
				  (icols >> downsample));

		const int bRows = transWeight0132
			? inChannelsPerBank * kcols * krows * ochs
			: outChannelsPerBank * kcols * krows * kchs;

		const int cRows = outChannelsPerBank * batches * orows * ocols;

		return acc ? cRows : aRows + bRows;
	}

  public:
	using ConvertOpToLLVMPattern<TileConvOp>::ConvertOpToLLVMPattern;
	explicit GemminiTileConvLowering(LLVMTypeConverter &typeConverter,
		int64_t dim, int64_t addrLen, int64_t accRows, int64_t bankRows,
		size_t sizeOfElemT, size_t sizeOfAccT)
		: ConvertOpToLLVMPattern(typeConverter), dim(dim), addrLen(addrLen),
		  accRows(accRows), bankRows(bankRows), sizeOfElemT(sizeOfElemT),
		  sizeOfAccT(sizeOfAccT) {}
	LogicalResult matchAndRewrite(TileConvOp tileConvOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Value input = tileConvOp.getInput();
		Value output = tileConvOp.getOutput();
		Value weights = tileConvOp.getWeights();
		Value bias = tileConvOp.getBias();
		MemRefType inputType = dyn_cast<MemRefType>(input.getType());
		MemRefType biasType = dyn_cast<MemRefType>(bias.getType());
		ArrayRef<int64_t> inputShape = inputType.getShape();
		ArrayRef<int64_t> biasShape = biasType.getShape();

		Value outRowDimValue = tileConvOp.getOutRowDim();
		int outRowDim = getNumberFromValue(outRowDimValue);
		Value outColDimValue = tileConvOp.getOutColDim();
		int outColDim = getNumberFromValue(outColDimValue);
		Value kernelDimValue = tileConvOp.getKernelDim();
		int kernelDim = getNumberFromValue(kernelDimValue);
		int batchSize = inputShape[0];
		int inRowDim = inputShape[1];
		int inColDim = inputShape[2];
		int inChannels = inputShape[3];
		int outChannels = biasShape[0];
		int stride = tileConvOp.getStride();
		int inputDilation = tileConvOp.getInputDilation();
		int kernelDilation = tileConvOp.getKernelDilation();
		int padding = tileConvOp.getPadding();
		int act = tileConvOp.getAct();
		float scale = tileConvOp.getScale().convertToFloat();
		int poolSize = tileConvOp.getPoolSize();
		int poolStride = tileConvOp.getPoolStride();
		int poolPadding = tileConvOp.getPoolPadding();
		bool wrot180 = tileConvOp.getWrot180();
		bool transOutput1203 = tileConvOp.getTransOutput1203();
		bool transInput3120 = tileConvOp.getTransInput3120();
		bool transWeight1203 = tileConvOp.getTransWeight1203();
		bool transWeight0132 = tileConvOp.getTransWeight0132();
		Location loc = tileConvOp.getLoc();
		IntegerType i64Type = rewriter.getI64Type();
		auto outputType = cast<MemRefType>(output.getType());
		auto outputPitch = getOutputRowPitchInPixels(outputType);
		if (failed(outputPitch) || !isPacked(inputType) || !isPacked(biasType) ||
			!isPacked(cast<MemRefType>(weights.getType())))
			return tileConvOp.emitOpError(
				"requires packed operands and a static output row pitch");
		if (*outputPitch != outColDim &&
			(poolSize != 0 || inRowDim != inColDim || outRowDim != outColDim))
			return tileConvOp.emitOpError(
				"padded output needs a square convolution without pooling");
		Value inputIndexCastOp = getElementAddress(input, loc, rewriter);
		Value outputIndexCastOp = getElementAddress(output, loc, rewriter);
		Value biasIndexCastOp = getElementAddress(bias, loc, rewriter);
		Value weightsIndexCastOp = getElementAddress(weights, loc, rewriter);
		const bool noPool = poolSize == 0;
		if (noPool) {
			poolSize = 1;
			poolStride = 1;
			poolPadding = 0;
		}
		const int poolOutRowDim =
			(outRowDim + 2 * poolPadding - poolSize) / poolStride + 1;
		const int poolOutColDim =
			(outColDim + 2 * poolPadding - poolSize) / poolStride + 1;
		const bool downsample = stride == 2 && kernelDim == 1 && padding == 0 &&
			noPool && inRowDim % 2 == 0 && inColDim % 2 == 0;
		int args[] = {batchSize, poolOutRowDim, poolOutColDim, outChannels,
			kernelDim, kernelDim, inChannels};
		const int maxArgs[] = {batchSize, poolOutRowDim, poolOutColDim,
			outChannels, kernelDim, kernelDim, inChannels};
		const int orowsIdx = 1;
		const int ocolsIdx = 2;
		const int outChannelsIdx = 3;
		const int inChannelsIdx = 6;
		const int maxSpadRows = (BANK_NUM * bankRows / 2);
		const int maxAccRows = (accRows / 2);
		int spadRows = tiledConvTotalSpadRows(false, stride, inputDilation,
			kernelDilation, downsample, transWeight0132, transInput3120,
			args[0], args[1], args[2], args[3], args[4], args[5], args[6],
			poolSize, poolStride);
		int accRows = tiledConvTotalSpadRows(true, stride, inputDilation,
			kernelDilation, downsample, transWeight0132, transInput3120,
			args[0], args[1], args[2], args[3], args[4], args[5], args[6],
			poolSize, poolStride);
		while (spadRows > maxSpadRows || accRows > maxAccRows) {
			int maxVal = -1;
			int maxIdx = -1;
			for (size_t i = 0; i < sizeof(args) / sizeof(args[0]); i++) {
				if (!(i == ocolsIdx && args[i] <= dim && args[orowsIdx] > 1) &&
					args[i] > maxVal) {
					maxVal = args[i];
					maxIdx = i;
				}
			}

			if (maxIdx == outChannelsIdx || maxIdx == inChannelsIdx) {
				if (args[maxIdx] % dim != 0) {
					args[maxIdx] = (args[maxIdx] / dim) * dim;
				} else {
					args[maxIdx] -= dim;
				}
				args[maxIdx] = args[maxIdx] == 0 ? 1 : args[maxIdx];
			} else {
				args[maxIdx]--;
			}
			spadRows = tiledConvTotalSpadRows(false, stride, inputDilation,
				kernelDilation, downsample, transWeight0132, transInput3120,
				args[0], args[1], args[2], args[3], args[4], args[5], args[6],
				poolSize, poolStride);
			accRows = tiledConvTotalSpadRows(true, stride, inputDilation,
				kernelDilation, downsample, transWeight0132, transInput3120,
				args[0], args[1], args[2], args[3], args[4], args[5], args[6],
				poolSize, poolStride);
		}
		bool notIncreased = false;
		while (!notIncreased) {
			notIncreased = true;

			int argsCandidate[] = {
				args[0], args[1], args[2], args[3], args[4], args[5], args[6]};
			argsCandidate[ocolsIdx]++;

			if (argsCandidate[ocolsIdx] > maxArgs[ocolsIdx])
				continue;

			spadRows = tiledConvTotalSpadRows(false, stride, inputDilation,
				kernelDilation, downsample, transWeight0132, transInput3120,
				argsCandidate[0], argsCandidate[1], argsCandidate[2],
				argsCandidate[3], argsCandidate[4], argsCandidate[5],
				argsCandidate[6], poolSize, poolStride);
			accRows = tiledConvTotalSpadRows(true, stride, inputDilation,
				kernelDilation, downsample, transWeight0132, transInput3120,
				argsCandidate[0], argsCandidate[1], argsCandidate[2],
				argsCandidate[3], argsCandidate[4], argsCandidate[5],
				argsCandidate[6], poolSize, poolStride);

			if (spadRows <= maxSpadRows && accRows <= maxAccRows) {
				args[ocolsIdx] = argsCandidate[ocolsIdx];
				notIncreased = false;
			}
		}

		bool nothingIncreased = false;
		while (!nothingIncreased) {
			nothingIncreased = true;
			for (size_t i = 0; i < sizeof(args) / sizeof(args[0]); i++) {
				int argsCandidate[] = {args[0], args[1], args[2], args[3],
					args[4], args[5], args[6]};
				argsCandidate[i]++;

				if (argsCandidate[i] > maxArgs[i])
					continue;
				spadRows = tiledConvTotalSpadRows(false, stride, inputDilation,
					kernelDilation, downsample, transWeight0132, transInput3120,
					argsCandidate[0], argsCandidate[1], argsCandidate[2],
					argsCandidate[3], argsCandidate[4], argsCandidate[5],
					argsCandidate[6], poolSize, poolStride);
				accRows = tiledConvTotalSpadRows(true, stride, inputDilation,
					kernelDilation, downsample, transWeight0132, transInput3120,
					argsCandidate[0], argsCandidate[1], argsCandidate[2],
					argsCandidate[3], argsCandidate[4], argsCandidate[5],
					argsCandidate[6], poolSize, poolStride);

				if (spadRows <= maxSpadRows && accRows <= maxAccRows) {
					args[i] = argsCandidate[i];
					nothingIncreased = false;
				}
			}
		}
		const bool isPlain = noPool && !downsample && batchSize == 1 &&
			outRowDim == outColDim && inputDilation == 1 && kernelDilation == 1 &&
			!wrot180 && !transOutput1203 && !transInput3120 &&
			!transWeight1203 && !transWeight0132;
		if (std::optional<ConvTile> tile = isPlain
				? pickConvTile(
					  {outRowDim, outChannels, inChannels, (int)stride, kernelDim})
				: std::nullopt) {
			args[orowsIdx] = tile->rows;
			args[ocolsIdx] = tile->cols;
			args[outChannelsIdx] = tile->outChannels;
			args[inChannelsIdx] = tile->inChannels;
			args[4] = args[5] = kernelDim;
		}
		const int batches = args[0];
		const int orows = args[1];
		const int ocols = args[2];
		const int ochs = args[3];
		const int krows = args[4];
		const int kcols = args[5];
		const int kchs = args[6];

		const int inStride = inChannels;
		const int outStride = outChannels;
		const int weightStride = outChannels;
		tiledConv(batchSize, inRowDim, inColDim, inChannels, outChannels,
			outRowDim, outColDim, stride, inputDilation, kernelDilation,
			padding, kernelDim, inStride, weightStride, outStride, wrot180,
			transOutput1203, transInput3120, transWeight1203, transWeight0132,
			batches, orows, ocols, ochs, krows, kcols, kchs, inputIndexCastOp,
			weightsIndexCastOp, biasIndexCastOp, outputIndexCastOp, act, scale,
			poolSize, noPool ? 0 : poolStride, poolPadding, tileConvOp,
			rewriter);

		insertFence(loc, rewriter);

		return success();
	}

  private:
	int64_t dim;
	int64_t addrLen;
	int64_t accRows;
	int64_t bankRows;
	size_t sizeOfElemT;
	size_t sizeOfAccT;
};

void mlir::populateGemminiLegalizeForLLVMExportPatterns(
	LLVMTypeConverter &converter, RewritePatternSet &patterns, int64_t dim,
	int64_t addrLen, int64_t accRows, int64_t bankRows, size_t sizeOfElemT,
	size_t sizeOfAccT, int64_t mxFormat, bool clampSingleBlockMvin,
	bool useLoopWs, bool dispatchDebug) {
	patterns.add<ForwardOperands<func::CallOp>,
		ForwardOperands<func::CallIndirectOp>, ForwardOperands<func::ReturnOp>>(
		converter, &converter.getContext());
	patterns.add<GemminiFlushLowering>(converter);
	patterns.add<GemminiConfigStLowering>(converter);
	patterns.add<GemminiConfigLdLowering>(converter, dim);
	patterns.add<GemminiMvinLowering>(converter, addrLen);
	patterns.add<GemminiMvin2Lowering>(converter, addrLen);
	patterns.add<GemminiMvin3Lowering>(converter, addrLen);
	patterns.add<GemminiMvoutLowering>(converter, addrLen);
	patterns.add<GemminiConfigExLowering>(converter, mxFormat);
	patterns.add<GemminiConfigNormLowering>(converter);
	patterns.add<GemminiPreloadZerosLowering>(converter, dim, addrLen);
	patterns.add<GemminiPreloadLowering>(converter, addrLen);
	patterns.add<GemminiComputePreloadedLowering>(converter, addrLen);
	patterns.add<GemminiComputeAccumulatedLowering>(converter, addrLen);
	patterns.add<GemminiTileMatMulLowering>(converter, dim, addrLen, accRows,
		bankRows, sizeOfElemT, sizeOfAccT, clampSingleBlockMvin, useLoopWs,
		mxFormat, dispatchDebug);
	patterns.add<GemminiTileConvLowering>(
		converter, dim, addrLen, accRows, bankRows, sizeOfElemT, sizeOfAccT);
}

void mlir::configureGemminiLegalizeForExportTarget(
	LLVMConversionTarget &target) {
	target.addLegalOp<FlushIntrOp, ConfigIntrOp, MvinIntrOp, Mvin2IntrOp,
		Mvin3IntrOp, MvoutIntrOp, PreloadIntrOp, ComputePreloadedIntrOp,
		ComputeAccumulatedIntrOp, LoopWsConfigBoundsIntrOp,
		LoopWsConfigAddrsABIntrOp, LoopWsConfigAddrsDCIntrOp,
		LoopWsConfigStridesABIntrOp, LoopWsConfigStridesDCIntrOp, LoopWsIntrOp,
		LoopConvWsConfig1IntrOp, LoopConvWsConfig2IntrOp,
		LoopConvWsConfig3IntrOp, LoopConvWsConfig4IntrOp,
		LoopConvWsConfig5IntrOp, LoopConvWsConfig6IntrOp, LoopConvWsIntrOp>();
	target.addIllegalOp<FlushOp, ConfigStOp, ConfigLdOp, ConfigExOp, MvinOp,
		Mvin2Op, Mvin3Op, MvoutOp, PrintOp, PreloadZerosOp, PreloadOp,
		ComputePreloadedOp, ComputeAccumulatedOp, TileMatMulOp, TileConvOp,
		ConfigNormOp>();
}

namespace mlir::iree_compiler::Gemmini {

static llvm::cl::opt<bool> clRoundResidualOperands(
	"iree-gemmini-round-residual-operands",
	llvm::cl::desc("Run rescaled int8 additions on Gemmini, which rounds each "
				   "operand before adding. Results can differ by a few units in "
				   "the last place from rounding once."),
	llvm::cl::init(false));

bool roundsResidualOperands() {
	return clRoundResidualOperands;
}

namespace {

struct LinearValue {
	SmallVector<double> coeffs;
	double constant = 0;
	double lo = -INFINITY, hi = INFINITY;
	// Float roundings that a single scaled load would not repeat.
	int64_t extraRoundings = 0;
	bool scaled = false;
	bool rounded = false;

	bool isConstant() const {
		return llvm::all_of(coeffs, [](double c) { return c == 0; });
	}
	bool isClamped() const { return lo != -INFINITY || hi != INFINITY; }
	std::pair<double, double> range() const {
		double low = constant, high = constant;
		for (double c : coeffs) {
			low += std::min(c * -128, c * 127);
			high += std::max(c * -128, c * 127);
		}
		return {std::min(std::max(low, lo), hi), std::min(std::max(high, lo), hi)};
	}
};

static std::optional<LinearValue> combine(
	const LinearValue &a, const LinearValue &b, double sign) {
	if (a.isClamped() || b.isClamped() || a.rounded || b.rounded)
		return std::nullopt;
	LinearValue r = a;
	for (auto [x, y] : llvm::zip_equal(r.coeffs, b.coeffs))
		x += sign * y;
	r.constant += sign * b.constant;
	r.extraRoundings += b.extraRoundings + (a.scaled || b.scaled);
	r.scaled |= b.scaled;
	return r;
}

static std::optional<LinearValue> clampValue(
	const LinearValue &a, const LinearValue &bound, bool isMax) {
	bool settled = a.rounded || (!a.scaled && !a.extraRoundings);
	if (!bound.isConstant() || !settled)
		return std::nullopt;
	LinearValue r = a;
	auto apply = [&](double x) {
		return isMax ? std::max(x, bound.constant) : std::min(x, bound.constant);
	};
	r.lo = apply(r.lo);
	r.hi = apply(r.hi);
	return r;
}

static std::optional<LinearValue> evaluate(
	Operation &op, ArrayRef<LinearValue> in, unsigned numOperands) {
	if (isa<arith::ExtSIOp>(op))
		return in[0];
	if (isa<arith::ConstantOp>(op)) {
		LinearValue r;
		r.coeffs.assign(numOperands, 0);
		APInt i;
		APFloat f(0.0f);
		if (matchPattern(op.getResult(0), m_ConstantInt(&i)))
			r.constant = i.getSExtValue();
		else if (op.getResult(0).getType().isF32() &&
			matchPattern(op.getResult(0), m_ConstantFloat(&f)))
			r.constant = f.convertToFloat();
		else
			return std::nullopt;
		return r;
	}
	if (isa<arith::SIToFPOp>(op) && op.getResult(0).getType().isF32())
		return in[0];
	if (isa<arith::TruncIOp>(op)) {
		auto [low, high] = in[0].range();
		int64_t width = op.getResult(0).getType().getIntOrFloatBitWidth();
		return low >= llvm::minIntN(width) && high <= llvm::maxIntN(width)
			? std::optional(in[0])
			: std::nullopt;
	}
	if (isa<arith::FPToSIOp>(op)) {
		auto [low, high] = in[0].range();
		int64_t width = op.getResult(0).getType().getIntOrFloatBitWidth();
		return in[0].rounded && low >= llvm::minIntN(width) &&
				high <= llvm::maxIntN(width)
			? std::optional(in[0])
			: std::nullopt;
	}
	if (isa<arith::AddIOp>(op))
		return combine(in[0], in[1], 1);
	if (isa<arith::SubIOp>(op))
		return combine(in[0], in[1], -1);
	if (isa<arith::AddFOp>(op)) {
		if (in[1].isConstant() && in[1].constant == 0)
			return in[0];
		return combine(in[0], in[1], 1);
	}
	if (isa<math::RoundEvenOp>(op)) {
		LinearValue r = in[0];
		r.rounded = true;
		return r;
	}
	if (isa<arith::MaxSIOp, arith::MaximumFOp>(op))
		return clampValue(in[0], in[1], /*isMax=*/true);
	if (isa<arith::MinSIOp, arith::MinimumFOp>(op))
		return clampValue(in[0], in[1], /*isMax=*/false);
	if (isa<arith::MulIOp, arith::MulFOp, arith::DivFOp>(op)) {
		bool divide = isa<arith::DivFOp>(op), isFloat = !isa<arith::MulIOp>(op);
		unsigned c = !divide && in[0].isConstant() ? 0 : 1;
		LinearValue r = in[1 - c];
		if (!in[c].isConstant() || r.isClamped() || r.rounded ||
			(divide && in[c].constant == 0))
			return std::nullopt;
		double k = divide ? 1.0 / in[c].constant : in[c].constant;
		for (double &x : r.coeffs)
			x *= k;
		r.constant *= k;
		if (isFloat) {
			bool mirrored = !divide || static_cast<float>(k) == k;
			r.extraRoundings += r.scaled || !mirrored;
			r.scaled = true;
		}
		return r;
	}
	return std::nullopt;
}

} // namespace

static std::optional<LinearValue> getOrEvaluate(
	Value value, const DenseMap<Value, LinearValue> &values, unsigned numOperands) {
	auto it = values.find(value);
	if (it != values.end())
		return it->second;
	auto constant = value.getDefiningOp<arith::ConstantOp>();
	return constant ? evaluate(*constant, {}, numOperands) : std::nullopt;
}

static std::optional<Int8Sum> matchLinearInt8Sum(linalg::GenericOp op) {
	if (op.getNumDpsInits() != 1 || op.hasDynamicShape() ||
		op.getNumLoops() == 0 || op.getNumLoops() != op.getNumParallelLoops())
		return std::nullopt;
	Block &body = *op.getBody();
	unsigned n = body.getNumArguments();
	DenseMap<Value, LinearValue> values;
	for (OpOperand &operand : op->getOpOperands()) {
		BlockArgument arg = body.getArgument(operand.getOperandNumber());
		if (arg.use_empty())
			continue;
		if (!arg.getType().isInteger(8) ||
			!op.getMatchingIndexingMap(&operand).isIdentity())
			return std::nullopt;
		LinearValue v;
		v.coeffs.assign(n, 0);
		v.coeffs[operand.getOperandNumber()] = 1;
		values[arg] = v;
	}
	if (!op.getIndexingMapsArray().back().isIdentity())
		return std::nullopt;

	DenseMap<Value, arith::CmpIOp> compares;
	for (Operation &inner : body.without_terminator()) {
		SmallVector<LinearValue> in;
		if (auto cmp = dyn_cast<arith::CmpIOp>(inner)) {
			compares[cmp.getResult()] = cmp;
			continue;
		}
		std::optional<LinearValue> result;
		if (auto select = dyn_cast<arith::SelectOp>(inner)) {
			arith::CmpIOp cmp = compares.lookup(select.getCondition());
			if (!cmp)
				return std::nullopt;
			using Predicate = arith::CmpIPredicate;
			Predicate order = cmp.getPredicate();
			bool isGreater = order == Predicate::sgt || order == Predicate::sge;
			bool isLess = order == Predicate::slt || order == Predicate::sle;
			Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
			bool picksLhs =
				lhs == select.getTrueValue() && rhs == select.getFalseValue();
			bool picksRhs =
				rhs == select.getTrueValue() && lhs == select.getFalseValue();
			if ((!isGreater && !isLess) || (!picksLhs && !picksRhs))
				return std::nullopt;
			auto a = getOrEvaluate(lhs, values, n);
			auto b = getOrEvaluate(rhs, values, n);
			if (a && b)
				result = clampValue(*a, *b, /*isMax=*/isGreater == picksLhs);
		} else {
			for (Value operand : inner.getOperands()) {
				auto v = getOrEvaluate(operand, values, n);
				if (!v)
					return std::nullopt;
				in.push_back(*v);
			}
			if (inner.getNumResults() != 1)
				return std::nullopt;
			result = evaluate(inner, in, n);
		}
		if (!result)
			return std::nullopt;
		values[inner.getResult(0)] = *result;
	}

	Value yielded = body.getTerminator()->getOperand(0);
	auto total = getOrEvaluate(yielded, values, n);
	if (!total || total->isConstant() || isa<BlockArgument>(yielded))
		return std::nullopt;
	Int8Sum plan;
	plan.widen = yielded.getType().isInteger(32);
	if (!plan.widen && !yielded.getType().isInteger(8))
		return std::nullopt;

	// The i8 store saturates and can apply ReLU. The i32 store does neither.
	double low = total->constant, high = total->constant;
	for (double c : total->coeffs) {
		low += std::min(c * -128, c * 127);
		high += std::max(c * -128, c * 127);
	}
	if (plan.widen && ((total->lo > low) || (total->hi < high)))
		return std::nullopt;
	if (!plan.widen) {
		plan.relu = total->lo == 0 && low < 0;
		if ((total->lo > low && total->lo != 0 && total->lo != -128) ||
			(total->hi < high && total->hi != 127))
			return std::nullopt;
	}

	auto isInteger = [](double c) { return c == std::trunc(c); };
	SmallVector<int64_t> used;
	for (auto [i, c] : llvm::enumerate(total->coeffs))
		if (c != 0)
			used.push_back(i);
	bool integral = !total->extraRoundings && isInteger(total->constant) &&
		llvm::all_of(total->coeffs, isInteger);
	double single = total->coeffs[used.front()];
	if (used.size() == 1 && !plan.widen && !total->extraRoundings &&
		total->constant == 0 && (integral || total->rounded)) {
		// Saturating the scaled load and then the store clamps to the same i8.
		plan.loads.push_back({used.front(), static_cast<float>(single)});
	} else if (integral) {
		// Loading -x saturates 128 to 127. This scale adds the missing 1, since
		// it rounds to 1 for x = -128 and to 0 for every other i8.
		constexpr float kMinInt8Carry = -0x1.00001p-8f;
		for (int64_t i : used) {
			int64_t c = total->coeffs[i], count = std::abs(c);
			plan.loads.push_back({i, c < 0 ? -1.0f : 1.0f, count});
			if (c < 0)
				plan.loads.push_back({i, kMinInt8Carry, count});
		}
		plan.constant = total->constant;
		if (plan.constant != 0)
			plan.loads.push_back({Int8Sum::kConstant, 1.0f});
	} else if (clRoundResidualOperands && total->rounded && !plan.widen &&
		total->constant == 0) {
		// Keep every load scale at most 1 so that no operand saturates.
		double largest = 1;
		for (int64_t i : used)
			largest = std::max(largest, std::abs(total->coeffs[i]));
		plan.storeScale = largest;
		for (int64_t i : used)
			plan.loads.push_back(
				{i, static_cast<float>(total->coeffs[i] / largest)});
	} else {
		return std::nullopt;
	}
	// Each load needs its own configuration slot, of which Gemmini has three.
	if (plan.loads.size() > 3 || plan.constant < -128 || plan.constant > 127 ||
		llvm::any_of(plan.loads, [](auto &load) { return load.repeat > 4; }))
		return std::nullopt;
	return plan;
}

static std::optional<Int8Sum> matchScaledCopy(linalg::GenericOp op) {
	if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 ||
		op.hasDynamicShape() || op.getNumLoops() == 0 ||
		op.getNumLoops() != op.getNumParallelLoops() ||
		!llvm::all_of(op.getIndexingMapsArray(),
			[](AffineMap map) { return map.isIdentity(); }))
		return std::nullopt;
	Block &body = *op.getBody();
	std::optional<Int8Function> function = matchInt8Function(
		body.getTerminator()->getOperand(0), /*throughProducers=*/false);
	if (!function || function->inputs.size() != 1 ||
		function->inputs.front() != body.getArgument(0))
		return std::nullopt;
	FailureOr<SmallVector<int8_t>> table = function->tabulate();
	std::optional<ScaledCopy> copy =
		succeeded(table) ? fitScaledCopy(*table) : std::nullopt;
	if (!copy)
		return std::nullopt;
	Int8Sum plan;
	plan.loads.push_back({0, copy->loadScale});
	plan.storeScale = copy->storeScale;
	plan.relu = copy->relu;
	return plan;
}

/// Whether the one scale of `plan` rounds like the several steps of `op`.
static bool isExactRescale(linalg::GenericOp op, const Int8Sum &plan) {
	if (plan.loads.size() != 1 || plan.loads[0].scale == 1.0f || plan.widen)
		return true;
	std::optional<Int8Function> function =
		matchInt8Function(op.getBody()->getTerminator()->getOperand(0),
			/*throughProducers=*/false);
	if (!function || function->inputs.size() != 1)
		return false;
	FailureOr<SmallVector<int8_t>> table = function->tabulate();
	return succeeded(table) &&
		computes({plan.loads[0].scale, plan.storeScale, plan.relu}, *table);
}

std::optional<Int8Sum> matchInt8Sum(linalg::GenericOp op) {
	std::optional<Int8Sum> plan = matchLinearInt8Sum(op);
	return plan && isExactRescale(op, *plan) ? plan : matchScaledCopy(op);
}

bool isStandaloneInt8Sum(linalg::GenericOp op) {
	return matchInt8Sum(op) &&
		llvm::none_of(op.getDpsInputs(), [](Value input) {
			while (Operation *def = input.getDefiningOp()) {
				if (!isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(def))
					return isa<linalg::LinalgOp>(def);
				input = def->getOperand(0);
			}
			return false;
		});
}

/// The op that fills the output of `op` just before it runs. Null if there is
/// none.
static linalg::FillOp getOutputFill(linalg::GenericOp op) {
	Value init = op.getDpsInits()[0];
	if (op.hasPureTensorSemantics())
		return init.getDefiningOp<linalg::FillOp>();
	Operation *previous = op->getPrevNode();
	while (previous && isMemoryEffectFree(previous))
		previous = previous->getPrevNode();
	auto fill = dyn_cast_or_null<linalg::FillOp>(previous);
	return fill && fill.getOutputs()[0] == init ? fill : nullptr;
}

std::optional<Int8MaxPool> matchInt8MaxPool(linalg::GenericOp op) {
	using utils::IteratorType;
	if (op.getNumDpsInputs() != 2 || op.getNumDpsInits() != 1 ||
		op.hasDynamicShape() ||
		op.getIteratorTypesArray() !=
			SmallVector<IteratorType>{IteratorType::parallel,
				IteratorType::parallel, IteratorType::parallel,
				IteratorType::reduction, IteratorType::reduction})
		return std::nullopt;
	Block &body = *op.getBody();
	Value in = body.getArgument(0), acc = body.getArgument(2);
	auto max =
		body.getTerminator()->getOperand(0).getDefiningOp<arith::MaxSIOp>();
	if (!max || !in.getType().isInteger(8) || max.getLhs() == max.getRhs() ||
		!llvm::is_contained({in, acc}, max.getLhs()) ||
		!llvm::is_contained({in, acc}, max.getRhs()))
		return std::nullopt;

	linalg::FillOp fill = getOutputFill(op);
	APInt start;
	if (!fill || !matchPattern(fill.getInputs()[0], m_ConstantInt(&start)) ||
		!start.isMinSignedValue())
		return std::nullopt;

	SmallVector<int64_t> loops = op.getStaticLoopRanges();
	int64_t size = loops[3];
	AffineExpr h, w, c, y, x;
	bindDims(op.getContext(), h, w, c, y, x);
	SmallVector<AffineMap> maps = op.getIndexingMapsArray();
	if (loops[4] != size || size < 2 || size > 3 ||
		maps[2] != AffineMap::get(5, 0, {h, w, c}, op.getContext()))
		return std::nullopt;
	for (int64_t stride : {1, 2, 3})
		if (maps[0] ==
			AffineMap::get(
				5, 0, {h * stride + y, w * stride + x, c}, op.getContext()))
			return Int8MaxPool{size, stride, fill};
	return std::nullopt;
}

namespace {

static void forEachChunk(OpBuilder &b, Location loc, int64_t total, int64_t step,
	function_ref<void(OpBuilder &, Value, int64_t)> body) {
	auto index = [&](int64_t v) {
		return b.create<arith::ConstantIndexOp>(loc, v).getResult();
	};
	int64_t whole = total / step * step;
	if (whole == step) {
		body(b, index(0), step);
	} else if (whole > 0) {
		auto loop =
			b.create<scf::ForOp>(loc, index(0), index(whole), index(step));
		OpBuilder inner = OpBuilder::atBlockTerminator(loop.getBody());
		body(inner, loop.getInductionVar(), step);
	}
	if (whole < total)
		body(b, index(whole), total - whole);
}

struct Emitter {
	Location loc;
	int64_t dim, addrLen, accRows;

	static constexpr uint32_t kAccumulator = 1u << 31, kAdd = 1u << 30,
							  kFull = 1u << 29;

	Value constant(OpBuilder &b, uint64_t v) const {
		return b.create<arith::ConstantOp>(
			loc, b.getI64IntegerAttr(static_cast<int64_t>(v)));
	}
	Value advance(
		OpBuilder &b, Value address, Value index, int64_t bytes) const {
		if (bytes == 0)
			return address;
		Value i = b.create<arith::IndexCastOp>(loc, b.getI64Type(), index);
		return b.create<arith::AddIOp>(
			loc, address, b.create<arith::MulIOp>(loc, i, constant(b, bytes)));
	}
	uint64_t local(uint64_t rows, uint64_t cols, uint32_t address) const {
		return rows << (addrLen + 16) | cols << addrLen | address;
	}
	/// The DMA does not mask bit 63, which the pointer lowering can set.
	Value getDmaAddress(OpBuilder &b, Value memref) const {
		return b.create<arith::AndIOp>(loc, getElementAddress(memref, loc, b),
			constant(b, 0x7FFFFFFFFFFFFFFFULL));
	}
	void configureLoad(
		OpBuilder &b, uint64_t id, float scale, int64_t rowStride) const {
		b.create<ConfigIntrOp>(loc,
			constant(b,
				(uint64_t)scale_t_to_scale_t_bits(scale) << 32 |
					(uint64_t)dim << 16 | 1 << 8 | id << 3 |
					/*shrunk=*/1 << 2 | CONFIG_LD),
			constant(b, rowStride));
	}
};

struct Int8SumEmitter : Emitter {
	const Int8Sum &plan;

	struct Buffer {
		Value memref;
		Value address;
		SmallVector<int64_t> strides;
		int64_t rowStride = 0;
		int64_t bytes = 1;
	};

	LogicalResult emit(OpBuilder &b, linalg::GenericOp op);

  private:
	int64_t blocks() const {
		return plan.widen ? 1 : std::max<int64_t>(1, std::min<int64_t>(4, MAX_BYTES / dim));
	}
	// `buffers` holds one entry per load, then the output.
	void configure(OpBuilder &b, ArrayRef<Buffer> buffers);
	void emitPanel(
		OpBuilder &b, ArrayRef<Buffer> buffers, int64_t rows, int64_t cols);
};

void Int8SumEmitter::configure(OpBuilder &b, ArrayRef<Buffer> buffers) {
	const Buffer &out = buffers.back();
	b.create<ConfigIntrOp>(loc,
		constant(b, (uint64_t)(plan.relu ? RELU : NO_ACTIVATION) << 2 | CONFIG_ST),
		constant(b,
			(uint64_t)acc_scale_t_to_acc_scale_t_bits(plan.storeScale) << 32 |
				(uint32_t)(out.rowStride * out.bytes)));
	for (auto [id, load] : llvm::enumerate(plan.loads))
		configureLoad(b, id, load.scale, buffers[id].rowStride);
}

void Int8SumEmitter::emitPanel(
	OpBuilder &b, ArrayRef<Buffer> buffers, int64_t rows, int64_t cols) {
	int64_t blockRows = blocks() * dim;
	int64_t loadCount = 0;
	for (const Int8Sum::Load &load : plan.loads)
		loadCount += load.repeat;
	// Gemmini may finish a later load first, even when both write the same
	// accumulator rows. A fence separates the overwriting loads from the
	// accumulating ones, so use the whole accumulator per fence.
	bool ordered = loadCount > 1;
	int64_t slots = ordered ? accRows / blockRows
							: std::min<int64_t>(4, accRows / 2 / blockRows);
	int64_t unroll = std::max<int64_t>(1, std::min<int64_t>(16, slots));
	forEachChunk(b, loc, cols, blockRows, [&](OpBuilder &b, Value c, int64_t w) {
		SmallVector<Value> columns;
		for (const Buffer &buffer : buffers)
			columns.push_back(advance(b, buffer.address, c,
				buffer.strides.empty() ? 0 : buffer.bytes));
		forEachChunk(b, loc, rows, unroll * dim,
			[&](OpBuilder &b, Value r, int64_t h) {
				SmallVector<Value> base;
				for (auto [buffer, column] : llvm::zip_equal(buffers, columns))
					base.push_back(
						advance(b, column, r, buffer.rowStride * buffer.bytes));
				auto forEachSlot = [&](auto body) {
					for (int64_t u = 0; u < h; u += dim) {
						auto at = [&](unsigned i) -> Value {
							int64_t skip =
								u * buffers[i].rowStride * buffers[i].bytes;
							return skip == 0
								? base[i]
								: b.create<arith::AddIOp>(
									  loc, base[i], constant(b, skip));
						};
						body(at, std::min(dim, h - u),
							kAccumulator | (uint32_t)(u * blocks()));
					}
				};
				auto load = [&](unsigned id, Value address, Value target) {
					if (id == 0)
						b.create<MvinIntrOp>(loc, address, target);
					else if (id == 1)
						b.create<Mvin2IntrOp>(loc, address, target);
					else
						b.create<Mvin3IntrOp>(loc, address, target);
				};
				forEachSlot([&](auto at, int64_t height, uint32_t slot) {
					load(0, at(0), constant(b, local(height, w, slot)));
				});
				if (ordered)
					insertFence(loc, b);
				forEachSlot([&](auto at, int64_t height, uint32_t slot) {
					for (auto [id, entry] : llvm::enumerate(plan.loads)) {
						int64_t repeat = entry.repeat - (id == 0 ? 1 : 0);
						if (repeat == 0)
							continue;
						Value address = at(id);
						Value target =
							constant(b, local(height, w, slot | kAdd));
						for (int64_t k = 0; k < repeat; ++k)
							load(id, address, target);
					}
					b.create<MvoutIntrOp>(loc, at(buffers.size() - 1),
						constant(b,
							local(height, w, plan.widen ? slot | kFull : slot)));
				});
			});
	});
}

LogicalResult Int8SumEmitter::emit(OpBuilder &b, linalg::GenericOp op) {
	SmallVector<int64_t> shape;
	SmallVector<unsigned> loops;
	for (auto [i, size] : llvm::enumerate(op.getStaticLoopRanges()))
		if (size != 1) {
			shape.push_back(size);
			loops.push_back(i);
		}
	if (shape.empty()) {
		shape.push_back(1);
		loops.push_back(0);
	}

	SmallVector<Buffer> buffers;
	auto addBuffer = [&](Value memref) -> LogicalResult {
		auto type = dyn_cast<MemRefType>(memref.getType());
		SmallVector<int64_t> strides;
		int64_t offset;
		if (!type || failed(type.getStridesAndOffset(strides, offset)))
			return failure();
		Buffer buffer;
		buffer.bytes = type.getElementTypeBitWidth() / 8;
		for (unsigned loop : loops) {
			if (ShapedType::isDynamic(strides[loop]))
				return failure();
			buffer.strides.push_back(strides[loop]);
		}
		if (shape.back() != 1 && buffer.strides.back() != 1)
			return failure();
		buffer.memref = memref;
		buffers.push_back(buffer);
		return success();
	};
	for (const Int8Sum::Load &load : plan.loads) {
		if (load.operand == Int8Sum::kConstant)
			buffers.emplace_back();
		else if (failed(addBuffer(op->getOperand(load.operand))))
			return failure();
	}
	if (failed(addBuffer(op.getDpsInits()[0])))
		return failure();

	for (auto [i, buffer] : llvm::enumerate(buffers)) {
		if (!buffer.memref) {
			auto type = MemRefType::get({blocks() * dim}, b.getI8Type());
			buffer.memref = b.create<memref::AllocaOp>(loc, type);
			Value fill = b.create<arith::ConstantOp>(
				loc, b.getI8IntegerAttr(static_cast<int8_t>(plan.constant)));
			auto index = [&](int64_t v) {
				return b.create<arith::ConstantIndexOp>(loc, v).getResult();
			};
			auto loop = b.create<scf::ForOp>(
				loc, index(0), index(type.getDimSize(0)), index(1));
			OpBuilder inner = OpBuilder::atBlockTerminator(loop.getBody());
			inner.create<memref::StoreOp>(
				loc, fill, buffer.memref, loop.getInductionVar());
		}
		buffer.address = getDmaAddress(b, buffer.memref);
	}

	int64_t cols = shape.pop_back_val();
	auto contiguous = [&](const Buffer &buffer) {
		return buffer.strides.empty() ||
			buffer.strides[shape.size() - 1] == cols;
	};
	while (!shape.empty() && llvm::all_of(buffers, contiguous))
		cols *= shape.pop_back_val();

	insertFence(loc, b);
	if (shape.empty()) {
		int64_t width = blocks() * dim, whole = cols / width * width;
		for (Buffer &buffer : buffers)
			buffer.rowStride = buffer.strides.empty() ? 0 : width;
		configure(b, buffers);
		if (whole)
			emitPanel(b, buffers, whole / width, width);
		if (whole < cols) {
			Value skip = b.create<arith::ConstantIndexOp>(loc, whole);
			for (Buffer &buffer : buffers)
				buffer.address = advance(b, buffer.address, skip,
					buffer.strides.empty() ? 0 : buffer.bytes);
			emitPanel(b, buffers, 1, cols - whole);
		}
	} else {
		int64_t rows = shape.pop_back_val();
		for (Buffer &buffer : buffers)
			buffer.rowStride =
				buffer.strides.empty() ? 0 : buffer.strides[shape.size()];
		configure(b, buffers);
		OpBuilder inner = b;
		for (auto [i, size] : llvm::enumerate(shape)) {
			auto index = [&](int64_t v) {
				return inner.create<arith::ConstantIndexOp>(loc, v).getResult();
			};
			auto loop = inner.create<scf::ForOp>(
				loc, index(0), index(size), index(1));
			inner = OpBuilder::atBlockTerminator(loop.getBody());
			for (Buffer &buffer : buffers)
				buffer.address =
					advance(inner, buffer.address, loop.getInductionVar(),
						buffer.strides.empty() ? 0
											   : buffer.strides[i] * buffer.bytes);
		}
		emitPanel(inner, buffers, rows, cols);
	}
	insertFence(loc, b);
	return success();
}

struct Int8MaxPoolEmitter : Emitter {
	const Int8MaxPool &pool;

	LogicalResult emit(OpBuilder &b, linalg::GenericOp op);

  private:
	int64_t covered(int64_t outputs) const {
		return (outputs - 1) * pool.stride + pool.size;
	}
	/// The most outputs in a row that read at most `inputs` inputs.
	int64_t fitting(int64_t inputs) const {
		return (inputs - pool.size) / pool.stride + 1;
	}
};

LogicalResult Int8MaxPoolEmitter::emit(OpBuilder &b, linalg::GenericOp op) {
	Value image = op.getDpsInputs()[0], result = op.getDpsInits()[0];
	SmallVector<int64_t> in, out;
	int64_t offset;
	if (failed(cast<MemRefType>(image.getType())
				   .getStridesAndOffset(in, offset)) ||
		failed(cast<MemRefType>(result.getType())
				   .getStridesAndOffset(out, offset)) ||
		llvm::any_of(in, ShapedType::isDynamic) ||
		llvm::any_of(out, ShapedType::isDynamic) || in[2] != 1 || out[2] != 1 ||
		out[0] % out[1] != 0)
		return failure();
	// The size fields of a pooled store are 8 bits wide.
	constexpr int64_t kMaxField = 255;
	int64_t outputPitch = out[0] / out[1];
	// Gemmini makes a pooled store wait for loads to its own accumulator bank
	// only, so a tile must not cross into the other of the two banks.
	int64_t bankRows = accRows / 2;
	if (outputPitch > kMaxField || bankRows < pool.size * pool.size)
		return failure();
	SmallVector<int64_t> loops = op.getStaticLoopRanges();
	int64_t cols =
		std::min(loops[1], fitting(std::min(kMaxField, bankRows / pool.size)));
	int64_t rows = std::min(
		loops[0], fitting(std::min(kMaxField, bankRows / covered(cols))));

	insertFence(loc, b);
	Value source = getDmaAddress(b, image), target = getDmaAddress(b, result);
	configureLoad(b, 0, 1.0f, in[1]);
	auto emitTile = [&](OpBuilder &b, Value from, Value to, int64_t height,
						int64_t width, int64_t channels, uint32_t bank) {
		int64_t inRows = covered(height), inCols = covered(width);
		b.create<ConfigIntrOp>(loc,
			constant(b,
				(uint64_t)inCols << 56 | (uint64_t)inRows << 48 |
					(uint64_t)width << 40 | (uint64_t)height << 32 |
					(uint64_t)outputPitch << 24 | pool.size << 6 |
					pool.stride << 4 | NO_ACTIVATION << 2 | CONFIG_ST),
			constant(b,
				(uint64_t)acc_scale_t_to_acc_scale_t_bits(1.0f) << 32 |
					(uint32_t)out[1]));
		for (int64_t y = 0; y < inRows; ++y)
			for (int64_t x = 0; x < inCols; x += dim)
				b.create<MvinIntrOp>(loc,
					b.create<arith::AddIOp>(
						loc, from, constant(b, y * in[0] + x * in[1])),
					constant(b,
						local(std::min(dim, inCols - x), channels,
							bank + y * inCols + x)));
		b.create<MvoutIntrOp>(loc, to, constant(b, local(0, channels, bank)));
	};
	forEachChunk(
		b, loc, loops[2], dim, [&](OpBuilder &b, Value c, int64_t channels) {
			Value from = advance(b, source, c, 1),
				  to = advance(b, target, c, 1);
			forEachChunk(b, loc, loops[1], cols,
				[&](OpBuilder &b, Value x, int64_t width) {
					Value fromColumn = advance(b, from, x, pool.stride * in[1]);
					Value toColumn = advance(b, to, x, out[1]);
					// One bank loads while the other stores.
					forEachChunk(b, loc, loops[0], 2 * rows,
						[&](OpBuilder &b, Value y, int64_t height) {
							Value fromRow =
								advance(b, fromColumn, y, pool.stride * in[0]);
							Value toRow = advance(b, toColumn, y, out[0]);
							emitTile(b, fromRow, toRow, std::min(rows, height),
								width, channels, kAccumulator);
							if (height <= rows)
								return;
							auto skip = [&](Value v, int64_t bytes) -> Value {
								return b.create<arith::AddIOp>(
									loc, v, constant(b, bytes));
							};
							emitTile(b,
								skip(fromRow, rows * pool.stride * in[0]),
								skip(toRow, rows * out[0]), height - rows,
								width, channels, kAccumulator + bankRows);
						});
				});
		});
	insertFence(loc, b);
	return success();
}

struct ZeroPadEmitter : Emitter {
	LogicalResult emit(OpBuilder &b, linalg::GenericOp op);
};

LogicalResult ZeroPadEmitter::emit(OpBuilder &b, linalg::GenericOp op) {
	ArrayRef<int64_t> pad =
		op->getAttrOfType<DenseI64ArrayAttr>(kZeroPadAttr).asArrayRef();
	int64_t top = pad[0], outRows = pad[2];
	memref::LoadOp load;
	op.walk([&](memref::LoadOp l) { load = l; });
	if (!load)
		return failure();
	Value image = load.getMemRef(), result = op.getDpsInits()[0];
	auto type = cast<MemRefType>(image.getType());
	if (!isPacked(type) || !isPacked(cast<MemRefType>(result.getType())))
		return failure();
	int64_t channels = type.getShape().back();
	int64_t batches = type.getRank() == 4 ? type.getDimSize(0) : 1;
	int64_t rows = type.getDimSize(type.getRank() - 3);
	int64_t middle = type.getDimSize(type.getRank() - 2) * channels;
	int64_t line = pad[3] * channels, left = pad[1] * channels;

	int64_t blocks = std::max<int64_t>(1, std::min<int64_t>(4, MAX_BYTES / dim));
	int64_t lineBytes = blocks * dim, slotRows = blocks * dim;
	insertFence(loc, b);
	b.create<ConfigIntrOp>(loc, constant(b, NO_ACTIVATION << 2 | CONFIG_ST),
		constant(b,
			(uint64_t)acc_scale_t_to_acc_scale_t_bits(1.0f) << 32 |
				(uint32_t)line));
	configureLoad(b, 0, 1.0f, middle);
	const int64_t zeroSlot = 0, firstImageSlot = slotRows;
	b.create<MvinIntrOp>(
		loc, constant(b, 0), constant(b, local(dim, lineBytes, zeroSlot)));
	constexpr int64_t kSlots = 4;

	Value source = getDmaAddress(b, image), target = getDmaAddress(b, result);
	auto forEachBlock = [&](OpBuilder &b, int64_t height, int64_t bytes,
							auto body) {
		forEachChunk(b, loc, height, dim, [&](OpBuilder &b, Value r, int64_t h) {
			forEachChunk(b, loc, bytes, kSlots * lineBytes,
				[&](OpBuilder &b, Value c, int64_t w) {
					for (int64_t skip = 0; skip < w; skip += lineBytes)
						body(b, r, c, skip, h, std::min(lineBytes, w - skip));
				});
		});
	};
	auto at = [&](OpBuilder &b, Value address, Value r, Value c, int64_t skip,
				  int64_t pitch) -> Value {
		return b.create<arith::AddIOp>(loc,
			advance(b, advance(b, address, r, pitch), c, 1), constant(b, skip));
	};
	auto clear = [&](OpBuilder &b, Value corner, int64_t skipped,
					 int64_t height, int64_t bytes) {
		forEachBlock(b, height, bytes,
			[&](OpBuilder &b, Value r, Value c, int64_t skip, int64_t h,
				int64_t w) {
				b.create<MvoutIntrOp>(loc,
					at(b, corner, r, c, skipped + skip, line),
					constant(b, local(h, w, zeroSlot)));
			});
	};
	forEachChunk(b, loc, batches, 1, [&](OpBuilder &b, Value n, int64_t) {
		Value read = advance(b, source, n, rows * middle);
		Value write = advance(b, target, n, outRows * line);
		int64_t first = top * line, last = first + rows * line;
		clear(b, write, 0, top, line);
		clear(b, write, first, rows, left);
		clear(b, write, first + left + middle, rows, line - left - middle);
		clear(b, write, last, outRows - top - rows, line);
		forEachBlock(b, rows, middle,
			[&](OpBuilder &b, Value r, Value c, int64_t skip, int64_t h,
				int64_t w) {
				int64_t slot = firstImageSlot + skip / lineBytes * slotRows;
				Value held = constant(b, local(h, w, slot));
				b.create<MvinIntrOp>(loc, at(b, read, r, c, skip, middle), held);
				b.create<MvoutIntrOp>(
					loc, at(b, write, r, c, first + left + skip, line), held);
			});
	});
	insertFence(loc, b);
	return success();
}

struct WindowedMatmulEmitter : Emitter {
	const WindowedMatmul &conv;
	int64_t bankRows;

	LogicalResult emit(OpBuilder &b, linalg::GenericOp op);
};

LogicalResult WindowedMatmulEmitter::emit(OpBuilder &b, linalg::GenericOp op) {
	Value image = op.getDpsInputs()[0], filter = op.getDpsInputs()[1],
		  result = op.getDpsInits()[0];
	SmallVector<int64_t> in, out;
	int64_t offset;
	if (failed(cast<MemRefType>(image.getType())
				   .getStridesAndOffset(in, offset)) ||
		failed(cast<MemRefType>(result.getType())
				   .getStridesAndOffset(out, offset)) ||
		llvm::any_of(in, ShapedType::isDynamic) ||
		llvm::any_of(out, ShapedType::isDynamic) ||
		!isPacked(cast<MemRefType>(filter.getType())))
		return failure();
	SmallVector<int64_t> sizes = op.getStaticLoopRanges();
	int64_t batches = 1, batchIn = 0, batchOut = 0;
	if (sizes.size() == 7) {
		batches = sizes.front(), batchIn = in.front(), batchOut = out.front();
		for (SmallVector<int64_t> *v : {&sizes, &in, &out})
			v->erase(v->begin());
	}
	int64_t H = sizes[0], W = sizes[1], F = sizes[2], Y = sizes[3], C = sizes[5];
	if (in[2] != 1 || in[1] != C || out[2] != 1)
		return failure();

	// A tile fills at most half of each memory, so that the next one loads while it
	// computes.
	int64_t depth = sizes[4] * C, accBlocks = accRows / 2 / dim,
			spadBlocks = BANK_NUM * bankRows / 2 / dim;
	int64_t tileI = std::min<int64_t>(llvm::divideCeil(W, dim), accBlocks);
	int64_t tileK = std::min<int64_t>(
		llvm::divideCeil(depth, dim), spadBlocks / (tileI + 1));
	int64_t tileJ = std::min<int64_t>({(int64_t)llvm::divideCeil(F, dim),
		accBlocks / tileI, spadBlocks / tileK - tileI});
	// Whole 64-byte lines load faster.
	int64_t line = std::max<int64_t>(1, 64 / dim);
	if (tileJ * dim < F && tileJ > line)
		tileJ = tileJ / line * line;

	insertFence(loc, b);
	llvm::APFloat one(1.0f);
	b.create<ConfigExOp>(loc, WEIGHT_STATIONARY, NO_ACTIVATION, /*sysShift=*/0,
		one, /*cStride=*/1, /*aStride=*/1, /*aTranspose=*/false,
		/*bTranspose=*/false);
	int64_t strideA = conv.strideW * C;
	b.create<ConfigStOp>(loc, constant(b, out[1] * 4), NO_ACTIVATION, one);
	for (auto [id, stride] : llvm::enumerate(ArrayRef<int64_t>{strideA, F, 0}))
		b.create<ConfigLdOp>(loc, constant(b, stride), one, /*shrunk=*/false, id);

	auto skip = [&](OpBuilder &b, Value address, int64_t bytes) -> Value {
		return b.create<arith::AddIOp>(loc, address, constant(b, bytes));
	};
	auto emitTile = [&](OpBuilder &b, Value a, Value weights, Value c,
						int64_t width, int64_t filters) {
		auto pad = [&](int64_t size) { return llvm::alignTo(size, dim) - size; };
		for (int64_t y = 0; y < Y; ++y) {
			for (int64_t k = 0; k < depth; k += tileK * dim) {
				int64_t cols = std::min(tileK * dim, depth - k);
				bool isFirst = y == 0 && k == 0;
				bool isLast = y == Y - 1 && k + cols == depth;
				b.create<LoopWsConfigBoundsIntrOp>(loc,
					constant(b,
						pad(cols) << 32 | pad(filters) << 16 | pad(width)),
					constant(b,
						llvm::divideCeil(cols, dim) << 32 |
							llvm::divideCeil(filters, dim) << 16 |
							llvm::divideCeil(width, dim)));
				b.create<LoopWsConfigAddrsABIntrOp>(loc,
					skip(b, a, y * conv.dilationH * in[0] + k),
					skip(b, weights, (y * depth + k) * F));
				Value none = constant(b, 0);
				b.create<LoopWsConfigAddrsDCIntrOp>(
					loc, none, isLast ? c : none);
				b.create<LoopWsConfigStridesABIntrOp>(
					loc, constant(b, strideA), constant(b, F));
				b.create<LoopWsConfigStridesDCIntrOp>(
					loc, none, constant(b, out[1]));
				b.create<LoopWsIntrOp>(loc,
					constant(b, /*fullC=*/1 << 1 | (isFirst ? 0 : 1)), none);
			}
		}
	};
	Value source = getDmaAddress(b, image), weights = getDmaAddress(b, filter),
		  target = getDmaAddress(b, result);
	forEachChunk(b, loc, batches, 1, [&](OpBuilder &b, Value n, int64_t) {
		Value a = advance(b, source, n, batchIn);
		Value c = advance(b, target, n, batchOut * 4);
		forEachChunk(b, loc, H, 1, [&](OpBuilder &b, Value h, int64_t) {
			Value aRow = advance(b, a, h, conv.strideH * in[0]);
			Value cRow = advance(b, c, h, out[0] * 4);
			for (int64_t w = 0; w < W; w += tileI * dim)
				for (int64_t f = 0; f < F; f += tileJ * dim)
					emitTile(b, skip(b, aRow, w * strideA), skip(b, weights, f),
						skip(b, cRow, (w * out[1] + f) * 4),
						std::min(tileI * dim, W - w),
						std::min(tileJ * dim, F - f));
		});
	});
	insertFence(loc, b);
	return success();
}

static void lowerInt8Generics(FunctionOpInterface func, int64_t dim,
	int64_t addrLen, int64_t accRows, int64_t bankRows) {
	SmallVector<linalg::GenericOp> generics;
	func.walk([&](linalg::GenericOp op) {
		if (op.hasPureBufferSemantics())
			generics.push_back(op);
	});
	for (linalg::GenericOp op : generics) {
		OpBuilder builder(op);
		Emitter base{op.getLoc(), dim, addrLen, accRows};
		if (op->hasAttr(kZeroPadAttr)) {
			if (succeeded(ZeroPadEmitter{base}.emit(builder, op)))
				op.erase();
			continue;
		}
		if (std::optional<Int8MaxPool> pool = matchInt8MaxPool(op)) {
			if (succeeded(Int8MaxPoolEmitter{base, *pool}.emit(builder, op))) {
				op.erase();
				pool->init.erase();
			}
			continue;
		}
		std::optional<WindowedMatmul> conv = matchWindowedMatmul(op);
		linalg::FillOp zeros = conv ? getOutputFill(op) : nullptr;
		if (zeros && matchPattern(zeros.getInputs()[0], m_Zero())) {
			if (succeeded(WindowedMatmulEmitter{base, *conv, bankRows}.emit(
					builder, op))) {
				op.erase();
				zeros.erase();
			}
			continue;
		}
		std::optional<Int8Sum> plan = matchInt8Sum(op);
		if (plan && succeeded(Int8SumEmitter{base, *plan}.emit(builder, op)))
			op.erase();
	}
}

} // namespace
} // namespace mlir::iree_compiler::Gemmini

//===----------------------------------------------------------------------===//
// Pass wrapper exposing the populate/configure helpers above as a plain
// FunctionOpInterface pass so it can be plugged into the Gemmini compiler
// pipeline alongside the recovery passes.
//===----------------------------------------------------------------------===//

#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Passes.h"

namespace mlir::iree_compiler::Gemmini {

#define GEN_PASS_DEF_GEMMINILEGALIZEFORLLVMEXPORTPASS
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Passes.h.inc"

namespace {

struct GemminiLegalizeForLLVMExportPass final
	: public impl::GemminiLegalizeForLLVMExportPassBase<
		  GemminiLegalizeForLLVMExportPass> {
	using Base = impl::GemminiLegalizeForLLVMExportPassBase<
		GemminiLegalizeForLLVMExportPass>;
	using Base::Base;

	explicit GemminiLegalizeForLLVMExportPass(
		const GemminiTransformOptions &transformOpts) {
		// Initialize the tablegen-generated pass options from the
		// in-memory descriptor. This is the path used by the host-scope
		// plugin pipeline; the textual-pipeline path goes through the
		// tablegen-parsed options directly.
		this->dim = transformOpts.target.dim;
		this->addrLen = transformOpts.target.addrLen;
		this->accRows = transformOpts.target.accRows;
		this->bankRows = transformOpts.target.bankRows;
		this->elemBits = transformOpts.target.elemBits;
		this->accBits = transformOpts.target.accBits;
		this->mxFormat = static_cast<int64_t>(transformOpts.target.mxFormat);
		this->commandIssue =
			transformOpts.target.commandIssue == CommandIssue::MMIO ? "mmio"
																	: "rocc";
		this->loopWs = transformOpts.target.useLoopWs;
		this->dispatchDebug = transformOpts.target.dispatchDebug;
	}

  void getDependentDialects(DialectRegistry &registry) const override {
    Base::getDependentDialects(registry);
    registry.insert<mlir::iree_compiler::IREE::Codegen::IREECodegenDialect>();
  }

	static bool isFence(Operation &op) {
		auto assembly = dyn_cast<LLVM::InlineAsmOp>(op);
		return assembly && assembly.getAsmString() == "fence";
	}

	// An alloca inside a loop takes new stack on every iteration.
	static void hoistAllocas(FunctionOpInterface func) {
		Block &entry = func.getFunctionBody().front();
		SmallVector<memref::AllocaOp> allocas;
		func.walk([&](memref::AllocaOp op) {
			if (op->getBlock() != &entry && op->getNumOperands() == 0)
				allocas.push_back(op);
		});
		for (memref::AllocaOp op : allocas)
			op->moveBefore(&entry, entry.begin());
	}

	// Gemmini holds back configuration commands while a LOOP_WS runs, and a
	// fence waits for it to finish. Matmuls that share one configuration can
	// overlap when both are issued once, around the loop.
	// A LOOP_WS that names a scratchpad half needs the fence. The next matmul
	// would load into that half while this one still computes from it.
	static void hoistSynchronization(scf::ForOp loop) {
		SmallVector<Operation *> before, after;
		bool started = false;
		for (Operation &op : loop.getBody()->without_terminator()) {
			if (isa<LoopWsConfigBoundsIntrOp, LoopWsConfigAddrsABIntrOp,
					LoopWsConfigAddrsDCIntrOp, LoopWsConfigStridesABIntrOp,
					LoopWsConfigStridesDCIntrOp, LoopWsIntrOp>(op)) {
				APInt flags;
				if (!after.empty() ||
					(isa<LoopWsIntrOp>(op) &&
						(!matchPattern(op.getOperand(0), m_ConstantInt(&flags)) ||
							flags.extractBitsAsZExtValue(4, 16) != 0)))
					return;
				started = true;
			} else if (isa<ConfigIntrOp, FlushIntrOp>(op) || isFence(op)) {
				if ((started && isa<ConfigIntrOp>(op)) ||
					!llvm::all_of(op.getOperands(), [](Value v) {
						return matchPattern(v, m_Constant());
					}))
					return;
				(started ? after : before).push_back(&op);
			} else if (!isPure(&op)) {
				return;
			}
		}
		if (!started)
			return;
		OpBuilder builder(loop);
		auto move = [&](Operation *op) {
			for (OpOperand &operand : op->getOpOperands())
				operand.set(
					builder.clone(*operand.get().getDefiningOp())->getResult(0));
			op->remove();
			builder.insert(op);
		};
		llvm::for_each(before, move);
		builder.setInsertionPointAfter(loop);
		llvm::for_each(after, move);
	}

	void runOnOperation() override {
		// See LowerTileToISA: this pass also runs from a textual executable
		// pipeline, potentially in a fresh worker MLIRContext.
		getContext().getOrLoadDialect<GemminiDialect>();
		auto func = getOperation();
		MLIRContext *ctx = &getContext();

		LowerToLLVMOptions llvmOptions(
			ctx, DataLayout::closest(func.getOperation()));
		LLVMTypeConverter converter(ctx, llvmOptions);

		RewritePatternSet patterns(ctx);
		// Hardware descriptor: read from the tablegen pass options. Defaults
		// (set in Passes.td) match the Spike libgemmini.so build (DIM=16,
		// ADDR_LEN=32, ACC_ROWS=1024, BANK_ROWS=4096, elem_t=int8_t,
		// acc_t=int32_t). Overridden via plugin flags
		// (--iree-gemmini-{dim,addr-len,acc-rows,bank-rows,elem-bits,acc-bits})
		// or via the textual pipeline syntax
		// `merlin-gemmini-legalize-for-llvm-export{dim=16 addr-len=32 ...}`
		// for the inside-dispatch codegen path.
		// IMPORTANT: addrLen MUST match libgemmini's runtime addr_len — see
		// dev-blog 14.13 for the symptom of a mismatch (silent SPAD-slot
		// corruption, matmul produces all zeros).
		const size_t sizeOfElemT =
			static_cast<size_t>(this->elemBits.getValue() / 8);
		const size_t sizeOfAccT =
			static_cast<size_t>(this->accBits.getValue() / 8);
		const bool clampSingleBlockMvin =
			this->commandIssue.getValue() == "mmio";
		const bool useLoopWs = this->loopWs.getValue();
		const bool dispatchDebug = this->dispatchDebug.getValue();
		populateGemminiLegalizeForLLVMExportPatterns(converter, patterns,
			this->dim.getValue(), this->addrLen.getValue(),
			this->accRows.getValue(), this->bankRows.getValue(), sizeOfElemT,
			sizeOfAccT, this->mxFormat.getValue(), clampSingleBlockMvin,
			useLoopWs, dispatchDebug);

		lowerInt8Generics(func, this->dim.getValue(), this->addrLen.getValue(),
			this->accRows.getValue(), this->bankRows.getValue());

		LLVMConversionTarget target(*ctx);
		configureGemminiLegalizeForExportTarget(target);
		// Anything not in the Gemmini illegal list stays legal.
		target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

		if (failed(applyPartialConversion(
				func.getOperation(), target, std::move(patterns)))) {
			return signalPassFailure();
		}
		hoistAllocas(func);
		func.walk(hoistSynchronization);
	}
};

} // namespace

// createGemminiLegalizeForLLVMExportPass() is auto-generated as a friend of
// GemminiLegalizeForLLVMExportPassBase by GEN_PASS_DEF_*; do not redeclare.

std::unique_ptr<Pass> createGemminiLegalizeForLLVMExportPassWithOptions(
	const GemminiTransformOptions &options) {
	return std::make_unique<GemminiLegalizeForLLVMExportPass>(options);
}

} // namespace mlir::iree_compiler::Gemmini
