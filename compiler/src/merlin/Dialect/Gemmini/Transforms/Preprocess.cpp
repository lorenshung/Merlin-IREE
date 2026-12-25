//===- Preprocess.cpp - Gemmini-friendly linalg-level rewrites -----------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
//===---------------------------------------------------------------------===//
//
// Linalg-level rewrites that benefit Gemmini regardless of whether we use the
// tensor-domain Gemmini ops (lowerBackToIREE=true) or stay on linalg.matmul
// for inside-dispatch RoCC codegen (lowerBackToIREE=false).
//
// Today this contains one pattern: ConvertDequantMaxPoolQuantPattern. The
// canonical QDQ-quantized max-pool dispatch in dronet/yolov8n wraps an f32
// max-pool with a `sitofp + mulf scale` dequant and a `divf scale + roundeven
// + clip + fptosi` requant. When the dequant and quant scales bit-match (the
// usual case for symmetric per-tensor quant), max() is positive-scalar-
// equivariant, so `divf(max(c*x_i), c) = max(x_i)` and the saturate+roundeven
// of an exact i8 is a no-op. Folding this round-trip away gives IREE's
// standard linalg.generic codegen an i8 max-pool to vectorize, instead of
// 11 MB of scalar f32 elementwise ops for dronet's dispatch_3.
//
// See the 2026-05-26 dev log / plan smooth-conjuring-lemur.md (Opt #1).
//
//===---------------------------------------------------------------------===//

#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ConvLoop.h"
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ExactStore.h"
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Int8Table.h"
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Passes.h"

#include <numeric>
#include <optional>

#include "iree/compiler/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallBitVector.h"

using namespace mlir;

namespace mlir::iree_compiler::Gemmini {

#define GEN_PASS_DEF_GEMMINIPREPROCESSPASS
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Passes.h.inc"

namespace {

static std::optional<double> getScalarFloatConstant(Value value) {
	Attribute attr;
	if (!matchPattern(value, m_Constant(&attr)))
		return std::nullopt;
	if (auto fa = dyn_cast<FloatAttr>(attr))
		return fa.getValueAsDouble();
	if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
		if (!dense.isSplat())
			return std::nullopt;
		return dense.getSplatValue<APFloat>().convertToDouble();
	}
	return std::nullopt;
}

static std::optional<double> resolveFloatValue(
	Value value, linalg::GenericOp genericOp) {
	if (auto blockArg = dyn_cast<BlockArgument>(value)) {
		if (blockArg.getOwner() == &genericOp.getRegion().front() &&
			blockArg.getArgNumber() < genericOp.getNumDpsInputs()) {
			return getScalarFloatConstant(
				genericOp.getDpsInputs()[blockArg.getArgNumber()]);
		}
	}
	return getScalarFloatConstant(value);
}

// Recognize the f32→i8 requantize body:
//   divf scale; roundeven; addf 0; max -128; min 127; fptosi
// Returns the divf scale constant on success.
static std::optional<double> matchQuantBody(linalg::GenericOp op) {
	Block &body = op.getRegion().front();
	SmallVector<Operation *> ops;
	for (Operation &nested : body.without_terminator())
		ops.push_back(&nested);
	auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
	if (!yield || ops.size() != 6)
		return std::nullopt;
	auto divf = dyn_cast<arith::DivFOp>(ops[0]);
	auto rnd = dyn_cast<math::RoundEvenOp>(ops[1]);
	auto add = dyn_cast<arith::AddFOp>(ops[2]);
	auto maxF = dyn_cast<arith::MaximumFOp>(ops[3]);
	auto minF = dyn_cast<arith::MinimumFOp>(ops[4]);
	auto cast = dyn_cast<arith::FPToSIOp>(ops[5]);
	if (!divf || !rnd || !add || !maxF || !minF || !cast)
		return std::nullopt;
	Value bbIn = body.getArgument(0);
	if (divf.getLhs() != bbIn)
		return std::nullopt;
	if (rnd.getOperand() != divf.getResult())
		return std::nullopt;
	if (add.getLhs() != rnd.getResult())
		return std::nullopt;
	if (maxF.getLhs() != add.getResult())
		return std::nullopt;
	if (minF.getLhs() != maxF.getResult())
		return std::nullopt;
	if (cast.getIn() != minF.getResult())
		return std::nullopt;
	if (yield.getOperand(0) != cast.getResult())
		return std::nullopt;
	auto scale = resolveFloatValue(divf.getRhs(), op);
	auto zp = resolveFloatValue(add.getRhs(), op);
	auto qmin = resolveFloatValue(maxF.getRhs(), op);
	auto qmax = resolveFloatValue(minF.getRhs(), op);
	if (!scale || !zp || !qmin || !qmax)
		return std::nullopt;
	if (*zp != 0.0 || *qmin != -128.0 || *qmax != 127.0)
		return std::nullopt;
	return scale;
}

// Recognize a permutation-only linalg.generic — single input, identity-yield
// body (`linalg.yield %in`), non-identity input indexing map, identity output
// indexing map.  Returns the input map (which represents the permutation as
// applied to the iteration space of the transpose op).
static std::optional<AffineMap> matchPermutationOnly(linalg::GenericOp op) {
	if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
		return std::nullopt;
	Block &body = op.getRegion().front();
	if (body.getOperations().size() != 1)
		return std::nullopt;
	auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
	if (!yield || yield.getNumOperands() != 1)
		return std::nullopt;
	if (yield->getOperand(0) != body.getArgument(0))
		return std::nullopt;
	auto maps = op.getIndexingMapsArray();
	if (maps.size() != 2)
		return std::nullopt;
	if (!maps[1].isIdentity())
		return std::nullopt;
	return maps[0];
}

// Recognize the i8→f32 dequant body: sitofp; mulf scale; yield.
static std::optional<double> matchDequantBody(linalg::GenericOp op) {
	if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
		return std::nullopt;
	Block &body = op.getRegion().front();
	SmallVector<Operation *> ops;
	for (Operation &nested : body.without_terminator())
		ops.push_back(&nested);
	auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
	if (!yield || ops.size() != 2)
		return std::nullopt;
	auto sitofp = dyn_cast<arith::SIToFPOp>(ops[0]);
	auto mulf = dyn_cast<arith::MulFOp>(ops[1]);
	if (!sitofp || !mulf)
		return std::nullopt;
	Value bbIn = body.getArgument(0);
	if (sitofp.getIn() != bbIn)
		return std::nullopt;
	if (mulf.getLhs() != sitofp.getResult())
		return std::nullopt;
	if (yield.getOperand(0) != mulf.getResult())
		return std::nullopt;
	auto inTy = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
	if (!inTy || !inTy.getElementType().isSignlessInteger(8))
		return std::nullopt;
	return resolveFloatValue(mulf.getRhs(), op);
}

// Same scalar dequantize form as above, but for an i32 contraction
// accumulator rather than an i8 activation.
static std::optional<double> matchI32DequantBody(linalg::GenericOp op) {
	if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
		return std::nullopt;
	Block &body = op.getRegion().front();
	SmallVector<Operation *> ops;
	for (Operation &nested : body.without_terminator())
		ops.push_back(&nested);
	auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
	if (!yield || ops.size() != 2)
		return std::nullopt;
	auto sitofp = dyn_cast<arith::SIToFPOp>(ops[0]);
	auto mulf = dyn_cast<arith::MulFOp>(ops[1]);
	if (!sitofp || !mulf || sitofp.getIn() != body.getArgument(0) ||
		mulf.getLhs() != sitofp.getResult() ||
		yield.getOperand(0) != mulf.getResult())
		return std::nullopt;
	auto inTy = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
	if (!inTy || !inTy.getElementType().isSignlessInteger(32))
		return std::nullopt;
	return resolveFloatValue(mulf.getRhs(), op);
}

// 5-loop sliding-window max-pool linalg.generic with body
// `arith.maximumf(in, out)` (commutative; either operand order).
static bool isMaximumFPoolBody(linalg::GenericOp op) {
	Block &body = op.getRegion().front();
	auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
	if (!yield || yield.getNumOperands() != 1)
		return false;
	auto maxF = yield->getOperand(0).getDefiningOp<arith::MaximumFOp>();
	if (!maxF)
		return false;
	if (body.getNumArguments() != 3)
		return false;
	Value bbInput = body.getArgument(0);
	Value bbOut = body.getArgument(2);
	bool ok = (maxF.getLhs() == bbInput && maxF.getRhs() == bbOut) ||
		(maxF.getLhs() == bbOut && maxF.getRhs() == bbInput);
	if (!ok)
		return false;
	// Body must be exactly maximumf + yield — nothing else.
	int count = 0;
	for (Operation &nested : body.without_terminator()) {
		(void)nested;
		++count;
	}
	return count == 1;
}

static tensor::PadOp lookThroughMaxPoolPad(Value &value) {
	auto pad = value.getDefiningOp<tensor::PadOp>();
	if (!pad || !pad.getResult().hasOneUse() || !pad.getType().hasStaticShape())
		return nullptr;
	Value padding = pad.getConstantPaddingValue();
	auto constant = padding ? getScalarFloatConstant(padding) : std::nullopt;
	if (!constant || !std::isinf(*constant) || *constant > 0.0)
		return nullptr;
	value = pad.getSource();
	return pad;
}

struct ConvertDequantMaxPoolQuantPattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp quantOp, PatternRewriter &rewriter) const override {
		if (!quantOp.hasPureTensorSemantics())
			return failure();
		if (quantOp.getNumDpsInputs() != 1 || quantOp.getNumDpsInits() != 1)
			return failure();
		auto outTy = dyn_cast<RankedTensorType>(quantOp.getResult(0).getType());
		if (!outTy || !outTy.getElementType().isSignlessInteger(8))
			return failure();
		auto maps = quantOp.getIndexingMapsArray();
		if (maps.size() != 2)
			return failure();
		if (!maps[0].isIdentity() || !maps[1].isIdentity())
			return failure();
		auto quantScale = matchQuantBody(quantOp);
		if (!quantScale)
			return failure();

		Value quantIn = quantOp.getDpsInputs()[0];
		auto poolOp = quantIn.getDefiningOp<linalg::GenericOp>();
		if (!poolOp || !poolOp.hasPureTensorSemantics())
			return failure();
		if (poolOp.getNumLoops() != 5)
			return failure();
		if (poolOp.getNumDpsInputs() != 2 || poolOp.getNumDpsInits() != 1)
			return failure();
		if (!quantIn.hasOneUse())
			return failure();
		if (!isMaximumFPoolBody(poolOp))
			return failure();
		auto iterTypes = poolOp.getIteratorTypesArray();
		if (iterTypes.size() != 5)
			return failure();
		if (iterTypes[0] != utils::IteratorType::parallel ||
			iterTypes[1] != utils::IteratorType::parallel ||
			iterTypes[2] != utils::IteratorType::parallel ||
			iterTypes[3] != utils::IteratorType::reduction ||
			iterTypes[4] != utils::IteratorType::reduction)
			return failure();

		auto poolMaps = poolOp.getIndexingMapsArray();
		if (poolMaps.size() != 3)
			return failure();
		linalg::GenericOp dequantOp = nullptr;
		linalg::GenericOp transposeOp = nullptr;
		tensor::PadOp padOp = nullptr;
		bool padAboveTranspose = false;
		Value shapeCarrier = nullptr;
		AffineMap windowMap;
		AffineMap kernelMap;
		AffineMap outputMap = poolMaps[2];
		// Try each pool input: it's either the dequant directly, or a
		// permutation-only generic that wraps the dequant (IREE's pre-
		// bufferization form keeps the input-layout transpose as a separate
		// op, which gets fused into the pool's indexing map only after
		// dispatch creation). When we walk through a transpose, the final
		// pool window map is `transpose.inputMap.compose(pool.windowMap)`
		// so the new i8 pool reads directly from the original i8 tensor in
		// its native layout.
		for (int idx = 0; idx < 2; ++idx) {
			Value v = poolOp.getDpsInputs()[idx];
			tensor::PadOp candidatePad = lookThroughMaxPoolPad(v);
			auto producer = v.getDefiningOp<linalg::GenericOp>();
			if (!producer)
				continue;
			AffineMap thisWindow = poolMaps[idx];
			Value source = v;
			linalg::GenericOp candidateTranspose = nullptr;
			if (!matchDequantBody(producer)) {
				if (auto permMap = matchPermutationOnly(producer)) {
					if (!source.hasOneUse())
						continue;
					thisWindow = permMap->compose(thisWindow);
					candidateTranspose = producer;
					source = producer.getDpsInputs()[0];
					if (!candidatePad)
						candidatePad = lookThroughMaxPoolPad(source);
					producer = source.getDefiningOp<linalg::GenericOp>();
					if (!producer)
						continue;
				}
			}
			if (matchDequantBody(producer)) {
				padOp = candidatePad;
				padAboveTranspose =
					candidatePad && candidateTranspose &&
					candidateTranspose.getDpsInputs()[0] !=
						candidatePad.getResult();
				dequantOp = producer;
				transposeOp = candidateTranspose;
				windowMap = thisWindow;
				shapeCarrier = poolOp.getDpsInputs()[1 - idx];
				kernelMap = poolMaps[1 - idx];
				break;
			}
		}
		if (!dequantOp || !shapeCarrier || padAboveTranspose)
			return failure();
		if (!dequantOp.getResult(0).hasOneUse())
			return failure();
		auto dequantScale = matchDequantBody(dequantOp);
		if (!dequantScale)
			return failure();

		auto asF32 = [](double d) {
			return llvm::APFloat((float)d).convertToFloat();
		};
		if (asF32(*dequantScale) != asF32(*quantScale))
			return failure();

		Value poolInit = poolOp.getDpsInits()[0];
		auto fillOp = poolInit.getDefiningOp<linalg::FillOp>();
		if (!fillOp || !poolInit.hasOneUse())
			return failure();
		auto fillValue = getScalarFloatConstant(fillOp.getDpsInputs()[0]);
		if (!fillValue || !std::isinf(*fillValue) || *fillValue >= 0.0)
			return failure();

		Location loc = quantOp.getLoc();
		Value origI8 = dequantOp.getDpsInputs()[0];
		if (padOp) {
			auto paddedTy = cast<RankedTensorType>(padOp.getType())
								.clone(rewriter.getIntegerType(8));
			Value lowest = rewriter.create<arith::ConstantOp>(
				loc, rewriter.getI8IntegerAttr(-128));
			origI8 = rewriter.create<tensor::PadOp>(loc, paddedTy, origI8,
				padOp.getMixedLowPad(), padOp.getMixedHighPad(), lowest);
		}
		auto shapeCarrierTy = cast<RankedTensorType>(shapeCarrier.getType());
		Value i8Kernel = rewriter.create<tensor::EmptyOp>(
			loc, shapeCarrierTy.getShape(), rewriter.getIntegerType(8));
		Value emptyOut = rewriter.create<tensor::EmptyOp>(
			loc, outTy.getShape(), outTy.getElementType());
		Value initVal = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI8IntegerAttr(-128));
		Value initI8 = rewriter
						   .create<linalg::FillOp>(
							   loc, ValueRange{initVal}, ValueRange{emptyOut})
						   .getResult(0);

		SmallVector<AffineMap> newMaps = {windowMap, kernelMap, outputMap};
		SmallVector<utils::IteratorType> newIterTypes = iterTypes;
		Value i8Pool =
			rewriter
				.create<linalg::GenericOp>(loc,
					/*resultTensorTypes=*/TypeRange{outTy},
					/*inputs=*/ValueRange{origI8, i8Kernel},
					/*outputs=*/ValueRange{initI8},
					/*indexingMaps=*/newMaps,
					/*iteratorTypes=*/newIterTypes,
					[&](OpBuilder &b, Location nestedLoc, ValueRange args) {
						Value maxv = b.create<arith::MaxSIOp>(
							nestedLoc, args[2], args[0]);
						b.create<linalg::YieldOp>(nestedLoc, maxv);
					})
				.getResult(0);

		rewriter.replaceOp(quantOp, i8Pool);
		rewriter.eraseOp(poolOp);
		rewriter.eraseOp(fillOp);
		if (transposeOp)
			rewriter.eraseOp(transposeOp);
		if (padOp)
			rewriter.eraseOp(padOp);
		rewriter.eraseOp(dequantOp);
		return success();
	}
};

// Gemmini stores channels last. A max pool from PyTorch writes channels first,
// and a copy on Rocket then moves them.
struct StorePoolChannelsLastPattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp transpose, PatternRewriter &rewriter) const override {
		std::optional<AffineMap> order = matchPermutationOnly(transpose);
		if (!order || order->getNumDims() != 3 || !order->isPermutation())
			return failure();
		Value stored = transpose.getDpsInputs()[0];
		auto pool = stored.getDefiningOp<linalg::GenericOp>();
		if (!pool || !stored.hasOneUse() || pool.getNumLoops() != 5 ||
			pool.getNumDpsInits() != 1 ||
			!isa<arith::MaxSIOp>(pool.getBody()->front()) ||
			pool.getIndexingMapsArray().back() !=
				AffineMap::getMultiDimIdentityMap(5, getContext())
					.getMajorSubMap(3))
			return failure();
		auto fill = pool.getDpsInits()[0].getDefiningOp<linalg::FillOp>();
		if (!fill)
			return failure();

		Location loc = pool.getLoc();
		auto type = cast<RankedTensorType>(transpose.getResult(0).getType());
		Value empty = rewriter.create<tensor::EmptyOp>(
			loc, type.getShape(), type.getElementType());
		Value init =
			rewriter.create<linalg::FillOp>(loc, fill.getInputs()[0], empty)
				.getResult(0);
		SmallVector<AffineExpr> dims(order->getResults());
		dims.push_back(rewriter.getAffineDimExpr(3));
		dims.push_back(rewriter.getAffineDimExpr(4));
		SmallVector<AffineMap> maps;
		for (AffineMap map : pool.getIndexingMapsArray())
			maps.push_back(map.replaceDimsAndSymbols(dims, {}, 5, 0));
		maps.back() = rewriter.getMultiDimIdentityMap(5).getMajorSubMap(3);
		auto last = rewriter.create<linalg::GenericOp>(loc, type,
			pool.getDpsInputs(), init, maps, pool.getIteratorTypesArray());
		rewriter.inlineRegionBefore(
			pool.getRegion(), last.getRegion(), last.getRegion().begin());
		rewriter.replaceOp(transpose, last);
		rewriter.eraseOp(pool);
		return success();
	}
};

// Keep a contraction's existing QDQ boundary on the contraction side of a
// shape-only expand. IREE otherwise outlines the i32 contraction by itself
// and leaves the dequantize/requantize in a later dispatch. Targets without
// full-width accumulator readout cannot legally materialize that intermediate
// i32 tensor. This is only a reassociation of elementwise work: the exact
// sitofp/mul/div/round/clip sequence and its constants are retained.
struct SinkExpandPastI32QDQPattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp quantOp, PatternRewriter &rewriter) const override {
		if (!quantOp.hasPureTensorSemantics() || !matchQuantBody(quantOp))
			return failure();
		auto quantTy = dyn_cast<RankedTensorType>(quantOp.getResult(0).getType());
		if (!quantTy || !quantTy.getElementType().isSignlessInteger(8))
			return failure();

		Value dequantValue = quantOp.getDpsInputs()[0];
		auto dequantOp = dequantValue.getDefiningOp<linalg::GenericOp>();
		auto inputScale =
			dequantOp ? matchI32DequantBody(dequantOp) : std::nullopt;
		if (!dequantOp || !inputScale || !dequantValue.hasOneUse())
			return failure();

		Value expandedValue = dequantOp.getDpsInputs()[0];
		auto expandOp = expandedValue.getDefiningOp<tensor::ExpandShapeOp>();
		if (!expandOp || !expandedValue.hasOneUse())
			return failure();
		Value contractionValue = expandOp.getSrc();
		auto matmulOp = contractionValue.getDefiningOp<linalg::MatmulOp>();
		if (!matmulOp || !contractionValue.hasOneUse())
			return failure();
		auto contractionTy = dyn_cast<RankedTensorType>(contractionValue.getType());
		if (!contractionTy || contractionTy.getRank() != 2 ||
			!contractionTy.getElementType().isSignlessInteger(32))
			return failure();
		if (!cast<RankedTensorType>(matmulOp.getDpsInputs()[0].getType())
				.getElementType().isSignlessInteger(8) ||
			!cast<RankedTensorType>(matmulOp.getDpsInputs()[1].getType())
				.getElementType().isSignlessInteger(8))
			return failure();

		auto outputScale = matchQuantBody(quantOp);
		if (!outputScale)
			return failure();
		Location loc = quantOp.getLoc();
		auto narrowTy = RankedTensorType::get(
			contractionTy.getShape(), rewriter.getIntegerType(8));
		Value empty = rewriter.create<tensor::EmptyOp>(
			loc, narrowTy.getShape(), narrowTy.getElementType());
		AffineMap id = rewriter.getMultiDimIdentityMap(2);
		SmallVector<utils::IteratorType> iterators(
			2, utils::IteratorType::parallel);
		Value narrow = rewriter
			.create<linalg::GenericOp>(loc, TypeRange{narrowTy},
				ValueRange{contractionValue}, ValueRange{empty},
				ArrayRef<AffineMap>{id, id}, iterators,
				[&](OpBuilder &b, Location bodyLoc, ValueRange args) {
					Value inScale = b.create<arith::ConstantOp>(bodyLoc,
						b.getF32FloatAttr(static_cast<float>(*inputScale)));
					Value outScale = b.create<arith::ConstantOp>(bodyLoc,
						b.getF32FloatAttr(static_cast<float>(*outputScale)));
					Value zero = b.create<arith::ConstantOp>(bodyLoc,
						b.getF32FloatAttr(0.0f));
					Value lo = b.create<arith::ConstantOp>(bodyLoc,
						b.getF32FloatAttr(-128.0f));
					Value hi = b.create<arith::ConstantOp>(bodyLoc,
						b.getF32FloatAttr(127.0f));
					Value fp = b.create<arith::SIToFPOp>(
						bodyLoc, b.getF32Type(), args[0]);
					Value scaled = b.create<arith::MulFOp>(bodyLoc, fp, inScale);
					Value divided =
						b.create<arith::DivFOp>(bodyLoc, scaled, outScale);
					Value rounded = b.create<math::RoundEvenOp>(bodyLoc, divided);
					Value shifted = b.create<arith::AddFOp>(bodyLoc, rounded, zero);
					Value clippedLo =
						b.create<arith::MaximumFOp>(bodyLoc, shifted, lo);
					Value clippedHi =
						b.create<arith::MinimumFOp>(bodyLoc, clippedLo, hi);
					Value result = b.create<arith::FPToSIOp>(
						bodyLoc, b.getIntegerType(8), clippedHi);
					b.create<linalg::YieldOp>(bodyLoc, result);
				})
			.getResult(0);

		Value expandedNarrow = rewriter.create<tensor::ExpandShapeOp>(
			loc, quantTy, narrow, expandOp.getReassociationIndices());
		rewriter.replaceOp(quantOp, expandedNarrow);
		return success();
	}
};

// Keep a quantized classifier on the narrow Gemmini store path. ONNX QDQ
// represents its integer bias as an f32 tensor after dequantization, yielding:
//
//   collapse(matmul_i32) -> dequant(accScale) -> addf(bias_f32)
//                        -> quant(outputScale)
//
// Materializing the matmul result requires a full-width accumulator MVOUT,
// which is not implemented by lean Gemmini configurations. Recover the exact
// integer bias (the source bias is itself QDQ), move the add before the QDQ,
// and keep the result rank-2 until after requantization. The normal
// matmul+bias+rescale lowering then emits D plus a narrow i8 C store.
struct FoldF32BiasQDQIntoI32MatmulPattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp quantOp, PatternRewriter &rewriter) const override {
		if (!quantOp.hasPureTensorSemantics() ||
			quantOp.getNumDpsInputs() != 1 || quantOp.getNumDpsInits() != 1)
			return failure();
		auto outputScale = matchQuantBody(quantOp);
		auto quantTy = dyn_cast<RankedTensorType>(quantOp.getResult(0).getType());
		if (!outputScale || !quantTy || quantTy.getRank() != 1 ||
			!quantTy.getElementType().isSignlessInteger(8))
			return failure();

		Value addValue = quantOp.getDpsInputs()[0];
		auto addOp = addValue.getDefiningOp<linalg::GenericOp>();
		if (!addOp || !addValue.hasOneUse() || addOp.getNumDpsInputs() != 2 ||
			addOp.getNumDpsInits() != 1)
			return failure();
		auto addMaps = addOp.getIndexingMapsArray();
		if (addMaps.size() != 3 || !addMaps[0].isIdentity() ||
			!addMaps[1].isIdentity() || !addMaps[2].isIdentity())
			return failure();
		Block &addBody = addOp.getRegion().front();
		auto addYield = dyn_cast<linalg::YieldOp>(addBody.getTerminator());
		if (!addYield || addBody.getNumArguments() != 3)
			return failure();
		auto addf = addYield.getOperand(0).getDefiningOp<arith::AddFOp>();
		if (!addf)
			return failure();
		Value addA = addBody.getArgument(0), addB = addBody.getArgument(1);
		if (!((addf.getLhs() == addA && addf.getRhs() == addB) ||
				(addf.getLhs() == addB && addf.getRhs() == addA)))
			return failure();
		int dequantIndex = -1;
		linalg::GenericOp dequantOp;
		std::optional<double> inputScale;
		for (int i = 0; i < 2; ++i) {
			auto candidate =
				addOp.getDpsInputs()[i].getDefiningOp<linalg::GenericOp>();
			auto scale = candidate ? matchI32DequantBody(candidate) : std::nullopt;
			if (scale) {
				dequantIndex = i;
				dequantOp = candidate;
				inputScale = scale;
				break;
			}
		}
		if (dequantIndex < 0 || !dequantOp.getResult(0).hasOneUse())
			return failure();
		Value collapsedValue = dequantOp.getDpsInputs()[0];
		auto collapseOp = collapsedValue.getDefiningOp<tensor::CollapseShapeOp>();
		if (!collapseOp || !collapsedValue.hasOneUse())
			return failure();
		Value matmulValue = collapseOp.getSrc();
		auto matmulOp = matmulValue.getDefiningOp<linalg::MatmulOp>();
		auto matmulTy = dyn_cast<RankedTensorType>(matmulValue.getType());
		if (!matmulOp || !matmulValue.hasOneUse() || !matmulTy ||
			matmulTy.getRank() != 2 ||
			!matmulTy.getElementType().isSignlessInteger(32))
			return failure();
		Value biasF32 = addOp.getDpsInputs()[1 - dequantIndex];
		auto biasTy = dyn_cast<RankedTensorType>(biasF32.getType());
		if (!biasTy || biasTy.getRank() != 1 ||
			!biasTy.getElementType().isF32() ||
			biasTy.getNumElements() != matmulTy.getDimSize(1) ||
			matmulTy.getDimSize(0) != 1)
			return failure();

		Location loc = quantOp.getLoc();
		auto biasI32Ty =
			RankedTensorType::get(biasTy.getShape(), rewriter.getI32Type());
		Value biasEmpty = rewriter.create<tensor::EmptyOp>(
			loc, biasI32Ty.getShape(), biasI32Ty.getElementType());
		AffineMap id1 = rewriter.getMultiDimIdentityMap(1);
		Value biasI32 = rewriter
			.create<linalg::GenericOp>(loc, TypeRange{biasI32Ty},
				ValueRange{biasF32}, ValueRange{biasEmpty},
				ArrayRef<AffineMap>{id1, id1},
				ArrayRef<utils::IteratorType>{utils::IteratorType::parallel},
				[&](OpBuilder &b, Location bodyLoc, ValueRange args) {
					Value scale = b.create<arith::ConstantOp>(bodyLoc,
						b.getF32FloatAttr(static_cast<float>(*inputScale)));
					Value divided =
						b.create<arith::DivFOp>(bodyLoc, args[0], scale);
					Value rounded =
						b.create<math::RoundEvenOp>(bodyLoc, divided);
					Value integer = b.create<arith::FPToSIOp>(
						bodyLoc, b.getI32Type(), rounded);
					b.create<linalg::YieldOp>(bodyLoc, integer);
				})
			.getResult(0);

		SmallVector<ReassociationIndices> reassociation = {{0, 1}};
		Value bias2D = rewriter.create<tensor::ExpandShapeOp>(
			loc, matmulTy, biasI32, reassociation);
		Value addEmpty = rewriter.create<tensor::EmptyOp>(
			loc, matmulTy.getShape(), matmulTy.getElementType());
		AffineMap id2 = rewriter.getMultiDimIdentityMap(2);
		SmallVector<utils::IteratorType> iter2(
			2, utils::IteratorType::parallel);
		Value biased = rewriter
			.create<linalg::GenericOp>(loc, TypeRange{matmulTy},
				ValueRange{matmulValue, bias2D}, ValueRange{addEmpty},
				ArrayRef<AffineMap>{id2, id2, id2}, iter2,
				[&](OpBuilder &b, Location bodyLoc, ValueRange args) {
					Value sum = b.create<arith::AddIOp>(bodyLoc, args[0], args[1]);
					b.create<linalg::YieldOp>(bodyLoc, sum);
				})
			.getResult(0);

		auto narrowTy = RankedTensorType::get(
			matmulTy.getShape(), rewriter.getIntegerType(8));
		Value narrowEmpty = rewriter.create<tensor::EmptyOp>(
			loc, narrowTy.getShape(), narrowTy.getElementType());
		Value narrow = rewriter
			.create<linalg::GenericOp>(loc, TypeRange{narrowTy},
				ValueRange{biased}, ValueRange{narrowEmpty},
				ArrayRef<AffineMap>{id2, id2}, iter2,
				[&](OpBuilder &b, Location bodyLoc, ValueRange args) {
					Value inScale = b.create<arith::ConstantOp>(bodyLoc,
						b.getF32FloatAttr(static_cast<float>(*inputScale)));
					Value outScale = b.create<arith::ConstantOp>(bodyLoc,
						b.getF32FloatAttr(static_cast<float>(*outputScale)));
					Value zero = b.create<arith::ConstantOp>(
						bodyLoc, b.getF32FloatAttr(0.0f));
					Value lo = b.create<arith::ConstantOp>(
						bodyLoc, b.getF32FloatAttr(-128.0f));
					Value hi = b.create<arith::ConstantOp>(
						bodyLoc, b.getF32FloatAttr(127.0f));
					Value fp = b.create<arith::SIToFPOp>(
						bodyLoc, b.getF32Type(), args[0]);
					Value scaled = b.create<arith::MulFOp>(bodyLoc, fp, inScale);
					Value divided =
						b.create<arith::DivFOp>(bodyLoc, scaled, outScale);
					Value rounded = b.create<math::RoundEvenOp>(bodyLoc, divided);
					Value shifted = b.create<arith::AddFOp>(bodyLoc, rounded, zero);
					Value clippedLo =
						b.create<arith::MaximumFOp>(bodyLoc, shifted, lo);
					Value clippedHi =
						b.create<arith::MinimumFOp>(bodyLoc, clippedLo, hi);
					Value result = b.create<arith::FPToSIOp>(
						bodyLoc, b.getIntegerType(8), clippedHi);
					b.create<linalg::YieldOp>(bodyLoc, result);
				})
			.getResult(0);

		Value collapsedNarrow = rewriter.create<tensor::CollapseShapeOp>(
			loc, quantTy, narrow, reassociation);
		rewriter.replaceOp(quantOp, collapsedNarrow);
		return success();
	}
};

// Materialize a `linalg.transpose` for every `linalg.matmul` whose RHS
// indexing_maps encode an N×K (b-transposed) layout. Goal: convert the
// "b-only-transposed" matmul that `LowerBufferizedLinalgMatmulToTileMatmul`
// currently declines to lower (FireSim Shuttle Gemmini hangs on the
// b-transpose path) into a regular K×N matmul preceded by an explicit
// transpose. When the RHS is a constant (dronet's dispatch_11/20/29 all
// use `__constant_tensor_NxKxi8`), IREE folds the transpose at compile
// time so the runtime cost is zero. Once this rewrite fires, those three
// dispatches reach `tryMatchChainedResidualRescale` and the partial-fold
// (Opt #3) lights up.
//
// Match conditions:
//  - tensor-domain `linalg.matmul` with explicit `indexing_maps`
//  - LHS map is identity (d0,d2), output map (d0,d1) — only RHS encodes
//    the transpose (d1,d2)
//  - All operand types ranked 2D
struct MaterializeBTransposeAsLinalgTransposePattern final
	: OpRewritePattern<linalg::MatmulOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::MatmulOp op, PatternRewriter &rewriter) const override {
		if (!op.hasPureTensorSemantics())
			return failure();
		if (op.getNumDpsInputs() != 2 || op.getNumDpsInits() != 1)
			return failure();

		auto maps = op.getIndexingMapsArray();
		if (maps.size() != 3)
			return failure();
		MLIRContext *ctx = op.getContext();
		AffineExpr d0 = getAffineDimExpr(0, ctx);
		AffineExpr d1 = getAffineDimExpr(1, ctx);
		AffineExpr d2 = getAffineDimExpr(2, ctx);
		AffineMap lhsKxNMap = AffineMap::get(3, 0, {d0, d2}, ctx);
		AffineMap rhsKxNMap = AffineMap::get(3, 0, {d2, d1}, ctx);
		AffineMap rhsNxKMap = AffineMap::get(3, 0, {d1, d2}, ctx);
		AffineMap outMap = AffineMap::get(3, 0, {d0, d1}, ctx);
		// Only fire on b-only-transpose: LHS identity, RHS N×K, output
		// identity.
		if (maps[0] != lhsKxNMap)
			return failure();
		if (maps[1] != rhsNxKMap)
			return failure();
		if (maps[2] != outMap)
			return failure();

		Value rhs = op.getDpsInputs()[1];
		auto rhsTy = dyn_cast<RankedTensorType>(rhs.getType());
		if (!rhsTy || rhsTy.getRank() != 2)
			return failure();
		// Build a transpose to convert N×K → K×N.
		Location loc = op.getLoc();
		int64_t N = rhsTy.getDimSize(0);
		int64_t K = rhsTy.getDimSize(1);
		auto transposedTy =
			RankedTensorType::get({K, N}, rhsTy.getElementType());
		Value init = rewriter.create<tensor::EmptyOp>(
			loc, transposedTy.getShape(), transposedTy.getElementType());
		Value transposed = rewriter
							   .create<linalg::TransposeOp>(
								   loc, rhs, init, ArrayRef<int64_t>{1, 0})
							   ->getResult(0);

		// Re-emit the matmul with default (K×N) indexing.
		SmallVector<AffineMap> newMaps = {lhsKxNMap, rhsKxNMap, outMap};
		auto newMatmul = rewriter.create<linalg::MatmulOp>(loc,
			op.getResultTypes(), ValueRange{op.getDpsInputs()[0], transposed},
			ValueRange{op.getDpsInits()[0]});
		newMatmul.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(newMaps));
		// Preserve compilation_info / attrs so the IREE dispatch pipeline
		// hooks still apply.
		for (auto &attr : op->getAttrs()) {
			if (attr.getName() == "indexing_maps")
				continue;
			if (attr.getName() == "operandSegmentSizes")
				continue;
			newMatmul->setAttr(attr.getName(), attr.getValue());
		}
		rewriter.replaceOp(op, newMatmul.getResults());
		return success();
	}
};

// Split a 1-input linalg.generic whose body BEGINS with the canonical 8-op
// i32→i8 QDQ rescale chain (sitofp; mulf scale_in; divf scale_int;
// roundeven; addf 0; max -128; min 127; fptosi) and then CONTINUES with
// non-rescale logic (SiLU, layernorm tail, custom activations, etc.). This
// lights up yolov8n's matmul+SiLU+rescale dispatches: after the split,
// the first half is a clean QDQ rescale that the matmul-rescale fusion
// (Opt #0 in LowerTileToISA) picks up; the second half stays as a smaller
// elementwise dispatch that IREE codegens normally.
//
// Bit-exact because we re-emit the same instruction sequence verbatim —
// just sliced at the i8 boundary. The intermediate `fptosi → i8` is what
// IREE's downstream codegen already materializes anyway.
struct SplitRescaleHeadFromActivationTailPattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp gen, PatternRewriter &rewriter) const override {
		if (!gen.hasPureTensorSemantics())
			return failure();
		if (gen.getNumDpsInputs() != 1 || gen.getNumDpsInits() != 1)
			return failure();
		auto inTy = dyn_cast<RankedTensorType>(gen.getDpsInputs()[0].getType());
		auto outTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
		if (!inTy || !inTy.getElementType().isSignlessInteger(32))
			return failure();
		if (!outTy || !outTy.getElementType().isSignlessInteger(8))
			return failure();
		// All identity-mapped — the "head" rescale must be element-wise so
		// it can be split off cleanly.
		auto maps = gen.getIndexingMapsArray();
		if (maps.size() != 2)
			return failure();
		if (!maps[0].isIdentity() || !maps[1].isIdentity())
			return failure();

		Block &body = gen.getRegion().front();
		SmallVector<Operation *> ops;
		for (Operation &nested : body.without_terminator())
			ops.push_back(&nested);
		auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
		if (!yield || yield.getNumOperands() != 1)
			return failure();
		// Need MORE than the trivial 8-op rescale; otherwise this is the
		// shape `ConvertRequantizePattern` / `tryMatchI32ToI8Rescale`
		// already handle on their own.
		if (ops.size() <= 8)
			return failure();

		// The first 8 ops MUST be the canonical QDQ rescale.
		auto sf = dyn_cast<arith::SIToFPOp>(ops[0]);
		auto mf = dyn_cast<arith::MulFOp>(ops[1]);
		auto df = dyn_cast<arith::DivFOp>(ops[2]);
		auto rd = dyn_cast<math::RoundEvenOp>(ops[3]);
		auto af = dyn_cast<arith::AddFOp>(ops[4]);
		auto mx = dyn_cast<arith::MaximumFOp>(ops[5]);
		auto mn = dyn_cast<arith::MinimumFOp>(ops[6]);
		auto fp = dyn_cast<arith::FPToSIOp>(ops[7]);
		if (!sf || !mf || !df || !rd || !af || !mx || !mn || !fp)
			return failure();
		Value mmIn = body.getArgument(0);
		if (sf.getIn() != mmIn)
			return failure();
		if (mf.getLhs() != sf.getResult())
			return failure();
		if (df.getLhs() != mf.getResult())
			return failure();
		if (rd.getOperand() != df.getResult())
			return failure();
		if (af.getLhs() != rd.getResult())
			return failure();
		if (mx.getLhs() != af.getResult())
			return failure();
		if (mn.getLhs() != mx.getResult())
			return failure();
		if (fp.getIn() != mn.getResult())
			return failure();
		// Validate the constants: zp=0, qmin=-128, qmax=127.
		auto check = [&](Value v, double exp) {
			auto cst = v.getDefiningOp<arith::ConstantOp>();
			if (!cst)
				return false;
			auto attr = dyn_cast<FloatAttr>(cst.getValue());
			return attr && attr.getValueAsDouble() == exp;
		};
		if (!check(af.getRhs(), 0.0))
			return failure();
		if (!check(mx.getRhs(), -128.0))
			return failure();
		if (!check(mn.getRhs(), 127.0))
			return failure();
		auto scaleInCst = mf.getRhs().getDefiningOp<arith::ConstantOp>();
		auto scaleIntCst = df.getRhs().getDefiningOp<arith::ConstantOp>();
		if (!scaleInCst || !scaleIntCst)
			return failure();

		// Build generic 1: same shape, only the first 8 ops, yield the
		// fptosi result.
		Location loc = gen.getLoc();
		Value mmI8Empty = rewriter.create<tensor::EmptyOp>(
			loc, outTy.getShape(), rewriter.getIntegerType(8));
		Value scaleInVal = mf.getRhs();
		Value scaleIntVal = df.getRhs();
		Value zeroVal = af.getRhs();
		Value cMinVal = mx.getRhs();
		Value cMaxVal = mn.getRhs();
		Value firstRescale =
			rewriter
				.create<linalg::GenericOp>(loc,
					/*resultTensorTypes=*/
					TypeRange{RankedTensorType::get(
						outTy.getShape(), rewriter.getIntegerType(8))},
					/*inputs=*/ValueRange{gen.getDpsInputs()[0]},
					/*outputs=*/ValueRange{mmI8Empty},
					/*indexingMaps=*/SmallVector<AffineMap>{maps[0], maps[1]},
					/*iteratorTypes=*/gen.getIteratorTypesArray(),
					[&](OpBuilder &b, Location nl, ValueRange args) {
						Value a = b.create<arith::SIToFPOp>(
							nl, b.getF32Type(), args[0]);
						Value bv = b.create<arith::MulFOp>(nl, a, scaleInVal);
						Value c = b.create<arith::DivFOp>(nl, bv, scaleIntVal);
						Value d = b.create<math::RoundEvenOp>(nl, c);
						Value e = b.create<arith::AddFOp>(nl, d, zeroVal);
						Value f = b.create<arith::MaximumFOp>(nl, e, cMinVal);
						Value g = b.create<arith::MinimumFOp>(nl, f, cMaxVal);
						Value h = b.create<arith::FPToSIOp>(
							nl, b.getIntegerType(8), g);
						b.create<linalg::YieldOp>(nl, h);
					})
				.getResult(0);

		// Build generic 2: same shape, ins = i8 intermediate, outs = the
		// original outs. Clone the body's remaining ops, remapping the
		// fptosi result (`fp.getResult()`) to the new bb-arg.
		Value newOutsEmpty = rewriter.create<tensor::EmptyOp>(
			loc, outTy.getShape(), outTy.getElementType());
		linalg::GenericOp tail = rewriter.create<linalg::GenericOp>(loc,
			/*resultTensorTypes=*/TypeRange{outTy},
			/*inputs=*/ValueRange{firstRescale},
			/*outputs=*/ValueRange{newOutsEmpty},
			/*indexingMaps=*/SmallVector<AffineMap>{maps[0], maps[1]},
			/*iteratorTypes=*/gen.getIteratorTypesArray(),
			/*bodyBuild=*/nullptr);
		{
			OpBuilder::InsertionGuard g(rewriter);
			Block *newBlock = rewriter.createBlock(&tail.getRegion(),
				tail.getRegion().end(),
				TypeRange{rewriter.getIntegerType(8), outTy.getElementType()},
				SmallVector<Location>{loc, loc});
			rewriter.setInsertionPointToStart(newBlock);
			IRMapping mapping;
			// Replace uses of the original fptosi result with the new bb-arg.
			mapping.map(fp.getResult(), newBlock->getArgument(0));
			for (size_t i = 8; i < ops.size(); ++i) {
				rewriter.clone(*ops[i], mapping);
			}
			// Re-emit the yield, mapping through.
			Value yieldedVal = yield.getOperand(0);
			Value newYielded = mapping.lookupOrDefault(yieldedVal);
			rewriter.create<linalg::YieldOp>(loc, newYielded);
		}
		rewriter.replaceOp(gen, tail.getResult(0));
		return success();
	}
};

// Opt #B (2026-05-26): fuse a `linalg.generic` broadcast (small N-element
// tensor → MxN with indexing map (d0,d1)->(d1) on input, identity on
// output, body `linalg.yield %in`) into the downstream `linalg.generic
// addi` (bias-add to matmul output). After this rewrite, the bias-add
// reads the SMALL source directly with broadcast indexing, the broadcast
// generic becomes dead, and `LowerTileToISA::findBiasAddConsumer` sees a
// rank-1 bias input — triggering `repeatingBias=true` on the emitted
// tile_matmul, which saves the per-dispatch ~25K MVIN-D cycles of
// loading a fully-materialized MxN i32 bias buffer.
//
// Why post-global-opt is the right stage: HoistIntoGlobalsPass runs LATER
// and would otherwise materialize the broadcast as a separate initializer
// dispatch (the 401KB `__hoisted_tensor_3136x32xi32` for dronet's
// dispatch_2). Rewriting here keeps the small tensor as the bias-add's
// only bias input — IREE's hoist then only promotes the 32-element
// constant, not the full 3136×32.
struct FuseBroadcastIntoBiasAddPattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp addOp, PatternRewriter &rewriter) const override {
		if (!addOp.hasPureTensorSemantics())
			return failure();
		if (addOp.getNumDpsInputs() != 2 || addOp.getNumDpsInits() != 1)
			return failure();
		auto outTy = dyn_cast<RankedTensorType>(addOp.getResult(0).getType());
		if (!outTy || !outTy.getElementType().isSignlessInteger(32))
			return failure();
		// Body must be exactly `arith.addi(in0, in1)`.
		Block &body = addOp.getRegion().front();
		if (body.getNumArguments() != 3)
			return failure();
		auto term = dyn_cast<linalg::YieldOp>(body.getTerminator());
		if (!term || term.getNumOperands() != 1)
			return failure();
		auto addi = term->getOperand(0).getDefiningOp<arith::AddIOp>();
		if (!addi)
			return failure();
		{
			Value a = body.getArgument(0), b = body.getArgument(1);
			Value lhs = addi.getLhs(), rhs = addi.getRhs();
			if (!((lhs == a && rhs == b) || (lhs == b && rhs == a)))
				return failure();
		}
		auto maps = addOp.getIndexingMapsArray();
		if (maps.size() != 3)
			return failure();
		// We require the OUTPUT and at least one INPUT to be identity (the
		// matmul-output side); the OTHER input is the bias candidate.
		if (!maps[2].isIdentity())
			return failure();

		MLIRContext *ctx = addOp.getContext();
		AffineExpr d0 = getAffineDimExpr(0, ctx);
		AffineExpr d1 = getAffineDimExpr(1, ctx);
		AffineMap broadcastMap = AffineMap::get(2, 0, {d1}, ctx);

		// Try each input as the bias candidate.
		for (int biasIdx = 0; biasIdx < 2; ++biasIdx) {
			int otherIdx = 1 - biasIdx;
			if (!maps[otherIdx].isIdentity())
				continue;
			// Only proceed if the current bias input has identity indexing
			// (otherwise the fusion has already happened or the pattern is
			// different).
			if (!maps[biasIdx].isIdentity())
				continue;
			Value biasInput = addOp.getDpsInputs()[biasIdx];
			auto biasProducer = biasInput.getDefiningOp<linalg::GenericOp>();
			if (!biasProducer)
				continue;
			if (biasProducer.getNumDpsInputs() != 1 ||
				biasProducer.getNumDpsInits() != 1)
				continue;
			auto producerMaps = biasProducer.getIndexingMapsArray();
			if (producerMaps.size() != 2)
				continue;
			if (producerMaps[0] != broadcastMap)
				continue;
			if (!producerMaps[1].isIdentity())
				continue;
			// Body must be `linalg.yield %in` (identity broadcast).
			Block &pbody = biasProducer.getRegion().front();
			if (pbody.getOperations().size() != 1)
				continue;
			auto pyield = dyn_cast<linalg::YieldOp>(pbody.getTerminator());
			if (!pyield || pyield.getNumOperands() != 1)
				continue;
			if (pyield->getOperand(0) != pbody.getArgument(0))
				continue;
			// Source tensor must be 1D (Nxi32). We rewrite the addi to read
			// it directly with broadcast indexing.
			Value broadcastSrc = biasProducer.getDpsInputs()[0];
			auto srcTy = dyn_cast<RankedTensorType>(broadcastSrc.getType());
			if (!srcTy || srcTy.getRank() != 1)
				continue;
			// Only one user of the broadcast result — if anything else
			// also reads it, leave it alone (would require keeping the
			// broadcast op).
			if (!biasInput.hasOneUse())
				continue;

			SmallVector<AffineMap> newMaps;
			for (int i = 0; i < 3; ++i)
				newMaps.push_back(i == biasIdx ? broadcastMap : maps[i]);
			SmallVector<Value> newInputs = addOp.getDpsInputs();
			newInputs[biasIdx] = broadcastSrc;

			rewriter.modifyOpInPlace(addOp, [&]() {
				addOp.setIndexingMapsAttr(
					rewriter.getAffineMapArrayAttr(newMaps));
				addOp->setOperand(biasIdx, broadcastSrc);
			});
			rewriter.eraseOp(biasProducer);
			return success();
		}
		return failure();
	}
};

// Opt#G — flatten yolov8n's 4D `matmul_like_*` QDQ generic into a 2D
// `linalg.matmul`. Form to match (post-global-opt, before dispatch creation):
//
//   linalg.generic {indexing_maps = [
//       (d0,d1,d2,d3) -> (d3, d1, d2),  // op0 = feat[c, h, w]
//       (d0,d1,d2,d3) -> (d0, d3),      // op1 = weight[f, c]
//       (d0,d1,d2,d3) -> (),            // zp0 (scalar)
//       (d0,d1,d2,d3) -> (),            // zp1 (scalar)
//       (d0,d1,d2,d3) -> (d0, d1, d2)], // out[f, h, w]
//     iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
//     ins(feat, weight, zp0, zp1 : tensor<CxHxWxi8>, tensor<FxCxi8>,
//                                   i32, i32)
//     outs(out_init : tensor<FxHxWxi32>) {
//   ^bb0(%in: i8, %in_w: i8, %in_zp0: i32, %in_zp1: i32, %out: i32):
//     %a = arith.extsi %in : i8 to i32
//     %a_z = arith.subi %a, %in_zp0
//     %b = arith.extsi %in_w : i8 to i32
//     %b_z = arith.subi %b, %in_zp1
//     %m = arith.muli %a_z, %b_z
//     %r = arith.addi %out, %m
//     linalg.yield %r
//   }
//
// When both zero-points are 0 (the common case for pt2e-quantized models),
// the subi ops are no-ops and the body collapses to canonical
// extsi/extsi/muli/addi. We rewrite to:
//   1. tensor.collapse_shape feat[C,H,W]    → [C, H*W]
//   2. tensor.collapse_shape out_init[F,H,W]→ [F, H*W]
//   3. linalg.matmul (weight as A=[F,C], feat_flat as B=[C,H*W], output map
//      [(d0,d2), (d2,d1), (d0,d1)]) — same b-only-transposed form
//      MaterializeBTransposeAsLinalgTransposePattern produces, so all
//      downstream patterns (ConvertNamedMatmulPattern, Opt#0/#3 folds)
//      pick it up naturally.
//   4. tensor.expand_shape result[F, H*W]   → [F, H, W]
//
// IREE's standard fold-reshape passes collapse the (collapse → matmul →
// expand) sandwich so no extra dispatches are generated; the dispatch sees
// only the matmul.
//
// Without this rewrite, every yolov8n matmul_like_* dispatch (matmul_like_
// 32x6400x32 at 167M cycles, matmul_like_64x1600x64 at 59M, etc., ~20
// total) falls through to scalar CPU codegen.
struct FlattenMatmulLike4DToMatmulPattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp gen, PatternRewriter &rewriter) const override {
		if (!gen.hasPureTensorSemantics())
			return failure();
		if (gen.getNumLoops() != 4)
			return failure();
		auto iters = gen.getIteratorTypesArray();
		if (iters[0] != utils::IteratorType::parallel ||
			iters[1] != utils::IteratorType::parallel ||
			iters[2] != utils::IteratorType::parallel ||
			iters[3] != utils::IteratorType::reduction)
			return failure();
		if (gen.getNumDpsInputs() != 4 || gen.getNumDpsInits() != 1)
			return failure();

		auto maps = gen.getIndexingMapsArray();
		if (maps.size() != 5)
			return failure();
		MLIRContext *ctx = gen.getContext();
		AffineExpr d0 = getAffineDimExpr(0, ctx);
		AffineExpr d1 = getAffineDimExpr(1, ctx);
		AffineExpr d2 = getAffineDimExpr(2, ctx);
		AffineExpr d3 = getAffineDimExpr(3, ctx);
		AffineMap featMap = AffineMap::get(4, 0, {d3, d1, d2}, ctx);
		AffineMap weightMap = AffineMap::get(4, 0, {d0, d3}, ctx);
		AffineMap scalarMap = AffineMap::get(4, 0, {}, ctx);
		AffineMap outMap = AffineMap::get(4, 0, {d0, d1, d2}, ctx);
		if (maps[0] != featMap || maps[1] != weightMap ||
			maps[2] != scalarMap || maps[3] != scalarMap || maps[4] != outMap)
			return failure();

		// Body: extsi, subi, extsi, subi, muli, addi, yield.
		Block &body = gen.getRegion().front();
		if (body.getNumArguments() != 5)
			return failure();
		SmallVector<Operation *> ops;
		for (Operation &nested : body.without_terminator())
			ops.push_back(&nested);
		if (ops.size() != 6)
			return failure();
		auto sf0 = dyn_cast<arith::ExtSIOp>(ops[0]);
		auto sb0 = dyn_cast<arith::SubIOp>(ops[1]);
		auto sf1 = dyn_cast<arith::ExtSIOp>(ops[2]);
		auto sb1 = dyn_cast<arith::SubIOp>(ops[3]);
		auto mul = dyn_cast<arith::MulIOp>(ops[4]);
		auto add = dyn_cast<arith::AddIOp>(ops[5]);
		auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
		if (!sf0 || !sb0 || !sf1 || !sb1 || !mul || !add || !yield)
			return failure();
		Value bbFeat = body.getArgument(0);
		Value bbW = body.getArgument(1);
		Value bbZp0 = body.getArgument(2);
		Value bbZp1 = body.getArgument(3);
		Value bbOut = body.getArgument(4);
		if (sf0.getIn() != bbFeat || sf1.getIn() != bbW)
			return failure();
		if (sb0.getLhs() != sf0.getResult() || sb0.getRhs() != bbZp0)
			return failure();
		if (sb1.getLhs() != sf1.getResult() || sb1.getRhs() != bbZp1)
			return failure();
		if (mul.getLhs() != sb0.getResult() || mul.getRhs() != sb1.getResult())
			return failure();
		if (!((add.getLhs() == bbOut && add.getRhs() == mul.getResult()) ||
				(add.getRhs() == bbOut && add.getLhs() == mul.getResult())))
			return failure();
		if (yield.getOperand(0) != add.getResult())
			return failure();

		// Require zero-points to be statically 0 — otherwise we'd need to
		// fold the zp arithmetic into a bias adjustment, which is doable
		// but out of scope for this rewrite.
		auto isZeroI32 = [](Value v) {
			auto cst = v.getDefiningOp<arith::ConstantOp>();
			if (!cst)
				return false;
			auto attr = dyn_cast<IntegerAttr>(cst.getValue());
			return attr && attr.getInt() == 0;
		};
		if (!isZeroI32(gen.getDpsInputs()[2]) ||
			!isZeroI32(gen.getDpsInputs()[3]))
			return failure();

		// Type checks.
		Value feat = gen.getDpsInputs()[0];
		Value weight = gen.getDpsInputs()[1];
		Value outInit = gen.getDpsInits()[0];
		auto featTy = dyn_cast<RankedTensorType>(feat.getType());
		auto wTy = dyn_cast<RankedTensorType>(weight.getType());
		auto outTy = dyn_cast<RankedTensorType>(outInit.getType());
		if (!featTy || !wTy || !outTy)
			return failure();
		if (featTy.getRank() != 3 || wTy.getRank() != 2 || outTy.getRank() != 3)
			return failure();
		if (!featTy.getElementType().isSignlessInteger(8))
			return failure();
		if (!wTy.getElementType().isSignlessInteger(8))
			return failure();
		if (!outTy.getElementType().isSignlessInteger(32))
			return failure();
		if (!featTy.hasStaticShape() || !outTy.hasStaticShape())
			return failure();
		// feat[C,H,W], weight[F,C], out[F,H,W].
		int64_t C = featTy.getDimSize(0);
		int64_t H = featTy.getDimSize(1);
		int64_t W = featTy.getDimSize(2);
		int64_t F = wTy.getDimSize(0);
		if (wTy.getDimSize(1) != C)
			return failure();
		if (outTy.getDimSize(0) != F || outTy.getDimSize(1) != H ||
			outTy.getDimSize(2) != W)
			return failure();

		Location loc = gen.getLoc();
		// Collapse feat[C,H,W] → [C, H*W]; collapse out_init[F,H,W] →
		// [F, H*W].
		SmallVector<ReassociationIndices> reassoc = {{0}, {1, 2}};
		auto featFlatTy =
			RankedTensorType::get({C, H * W}, featTy.getElementType());
		auto outFlatTy =
			RankedTensorType::get({F, H * W}, outTy.getElementType());
		Value featFlat = rewriter.create<tensor::CollapseShapeOp>(
			loc, featFlatTy, feat, reassoc);
		Value outFlat = rewriter.create<tensor::CollapseShapeOp>(
			loc, outFlatTy, outInit, reassoc);

		// linalg.matmul with weight as A (M×K=F×C) and feat_flat as B
		// (K×N=C×HW). Default linalg.matmul indexing maps are
		// [(d0,d2), (d2,d1), (d0,d1)] which match feat_flat's K×N
		// layout naturally.
		//
		// Note: tried alternative orientations (operand swap + double
		// transpose to get the "big M" geometry that dronet's fast
		// matmuls use) — produced bit-identical vmfb md5sum, indicating
		// IREE normalizes operand orientation downstream. The choice of
		// orientation at THIS level doesn't affect generated machine
		// code, so we use the simplest form here.
		AffineExpr e0 = getAffineDimExpr(0, ctx);
		AffineExpr e1 = getAffineDimExpr(1, ctx);
		AffineExpr e2 = getAffineDimExpr(2, ctx);
		SmallVector<AffineMap> matmulMaps = {
			AffineMap::get(3, 0, {e0, e2}, ctx), // lhs M×K
			AffineMap::get(3, 0, {e2, e1}, ctx), // rhs K×N
			AffineMap::get(3, 0, {e0, e1}, ctx), // out M×N
		};
		auto matmul =
			rewriter.create<linalg::MatmulOp>(loc, TypeRange{outFlatTy},
				ValueRange{weight, featFlat}, ValueRange{outFlat});
		matmul.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(matmulMaps));

		// Expand back to [F, H, W].
		Value expanded = rewriter.create<tensor::ExpandShapeOp>(
			loc, outTy, matmul.getResult(0), reassoc);

		rewriter.replaceOp(gen, expanded);
		return success();
	}
};

static bool isFloatMulAccBody(linalg::GenericOp op) {
	Block &body = op.getRegion().front();
	auto add = body.getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
	if (!add || !add.getType().isF32())
		return false;
	Value other = add.getLhs() == body.getArgument(2) ? add.getRhs()
		: add.getRhs() == body.getArgument(2)		  ? add.getLhs()
													  : Value();
	auto mul = other ? other.getDefiningOp<arith::MulFOp>() : nullptr;
	if (!mul || mul.getRhs() != body.getArgument(1))
		return false;
	auto widen = mul.getLhs().getDefiningOp<arith::ExtFOp>();
	return (widen ? widen.getIn() : mul.getLhs()) == body.getArgument(0);
}

// IREE spells a 1x1 convolution as
//   feat (h*s, w*s, c), weight (c, f) or (f, c) -> out (h, w, f).
struct FlattenPointwiseConvToMatmulPattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp conv, PatternRewriter &rewriter) const override {
		if (!conv.hasPureTensorSemantics() || conv.getNumLoops() != 4 ||
			conv.getNumDpsInputs() != 2 || conv.getNumDpsInits() != 1 ||
			conv.getNumParallelLoops() != 3 ||
			conv.getIteratorTypesArray()[3] != utils::IteratorType::reduction)
			return failure();
		Value feat = conv.getDpsInputs()[0], weight = conv.getDpsInputs()[1];
		auto featType = dyn_cast<RankedTensorType>(feat.getType());
		auto weightType = dyn_cast<RankedTensorType>(weight.getType());
		auto outType =
			dyn_cast<RankedTensorType>(conv.getDpsInits()[0].getType());
		if (!featType || !weightType || !outType || !featType.hasStaticShape() ||
			!weightType.hasStaticShape() || !outType.hasStaticShape() ||
			featType.getRank() != 3 || weightType.getRank() != 2 ||
			outType.getRank() != 3 || !featType.getElementType().isInteger(8) ||
			!weightType.getElementType().isInteger(8) ||
			!outType.getElementType().isInteger(32))
			return failure();

		AffineExpr h, w, f, c;
		bindDims(rewriter.getContext(), h, w, f, c);
		SmallVector<AffineMap> maps = conv.getIndexingMapsArray();
		AffineMap featMap = maps[0], weightMap = maps[1];
		SmallVector<int64_t> origin = featMap.compose({0, 0, 0, 0});
		int64_t strideH = featMap.compose({1, 0, 0, 0})[0] - origin[0];
		int64_t strideW = featMap.compose({0, 1, 0, 0})[1] - origin[1];
		bool weightIsFC = weightMap.getResult(0) == f && weightMap.getResult(1) == c;
		bool weightIsCF = weightMap.getResult(0) == c && weightMap.getResult(1) == f;
		if (strideH <= 0 || strideW <= 0 ||
			featMap !=
				AffineMap::get(4, 0, {h * strideH, w * strideW, c},
					rewriter.getContext()) ||
			(!weightIsFC && !weightIsCF) ||
			maps[2] != AffineMap::get(4, 0, {h, w, f}, rewriter.getContext()) ||
			!isMulAccBody(conv))
			return failure();

		Location loc = conv.getLoc();
		int64_t H = outType.getDimSize(0), W = outType.getDimSize(1);
		int64_t F = outType.getDimSize(2), C = featType.getDimSize(2);
		if (featType.getDimSize(0) != H || featType.getDimSize(1) != W) {
			Value sampled = rewriter.create<tensor::EmptyOp>(
				loc, ArrayRef<int64_t>{H, W, C}, featType.getElementType());
			AffineExpr x, y, z;
			bindDims(rewriter.getContext(), x, y, z);
			SmallVector<AffineMap> copyMaps{
				AffineMap::get(3, 0, {x * strideH, y * strideW, z},
					rewriter.getContext()),
				rewriter.getMultiDimIdentityMap(3)};
			SmallVector<utils::IteratorType> parallel(
				3, utils::IteratorType::parallel);
			feat = rewriter
					   .create<linalg::GenericOp>(loc, sampled.getType(), feat,
						   sampled, copyMaps, parallel,
						   [](OpBuilder &b, Location l, ValueRange args) {
							   b.create<linalg::YieldOp>(l, args[0]);
						   })
					   .getResult(0);
		}
		if (weightIsFC) {
			Value empty = rewriter.create<tensor::EmptyOp>(
				loc, ArrayRef<int64_t>{C, F}, weightType.getElementType());
			weight = rewriter
						 .create<linalg::TransposeOp>(
							 loc, weight, empty, ArrayRef<int64_t>{1, 0})
						 ->getResult(0);
		}
		SmallVector<ReassociationIndices> pixels = {{0, 1}, {2}};
		Value lhs = rewriter.create<tensor::CollapseShapeOp>(loc, feat, pixels);
		Value init = rewriter.create<tensor::CollapseShapeOp>(
			loc, conv.getDpsInits()[0], pixels);
		Value product = rewriter
							.create<linalg::MatmulOp>(loc, init.getType(),
								ValueRange{lhs, weight}, init)
							->getResult(0);
		rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
			conv, outType, product, pixels);
		return success();
	}
};

// IREE fuses a broadcast into the addition that reads it.
static bool readsPerChannelBias(OpOperand *bias) {
	auto add = cast<linalg::GenericOp>(bias->getOwner());
	AffineMap map = add.getMatchingIndexingMap(bias);
	auto broadcast = bias->get().getDefiningOp<linalg::LinalgOp>();
	if (map.isIdentity() && broadcast && broadcast.getNumDpsInputs() == 1)
		map = broadcast.getMatchingIndexingMap(broadcast.getDpsInputOperand(0));
	return isPerChannelBias(map);
}

/// The scalar that Gemmini holds in its accumulator once it has added the bias of
/// `op`, a matmul or convolution. Null if it cannot add that bias.
static Value getBiasedAccumulator(linalg::LinalgOp op) {
	Value acc = getElementwiseUse(op->getResult(0));
	if (!acc || !acc.hasOneUse())
		return nullptr;
	auto add = dyn_cast<arith::AddIOp>(*acc.user_begin());
	if (!add)
		return acc;
	auto bias = dyn_cast<BlockArgument>(
		add.getLhs() == acc ? add.getRhs() : add.getLhs());
	auto generic = cast<linalg::GenericOp>(add->getParentOp());
	if (!bias || bias.getArgNumber() >= generic.getNumDpsInputs() ||
		!readsPerChannelBias(generic.getDpsInputOperand(bias.getArgNumber())))
		return nullptr;
	return add;
}

/// The same for a convolution that Gemmini's convolution loop runs. Null if the
/// loop cannot run `conv`.
static Value getConvLoopAccumulator(linalg::GenericOp conv) {
	// IREE fuses a slice into the convolution, which leaves gaps between rows.
	if (!getConvLoopStride(conv) ||
		conv.getDpsInputs()[0].getDefiningOp<tensor::ExtractSliceOp>())
		return nullptr;
	return getBiasedAccumulator(conv);
}

static std::optional<ConvStore> matchConvLoop(linalg::GenericOp conv) {
	Value acc = getConvLoopAccumulator(conv);
	return acc ? matchConvStore(acc) : std::nullopt;
}

static bool isInt8Contraction(linalg::LinalgOp op) {
	return op.hasPureTensorSemantics() && op.getNumDpsInputs() == 2 &&
		op.getNumDpsInits() == 1 &&
		getElementTypeOrSelf(op.getDpsInputs()[0]).isInteger(8) &&
		getElementTypeOrSelf(op.getDpsInputs()[1]).isInteger(8) &&
		getElementTypeOrSelf(op.getDpsInits()[0]).isInteger(32);
}

static bool isInt8Conv(linalg::GenericOp conv) {
	return isInt8Contraction(conv) && conv.getNumLoops() == 6 &&
		isMulAccBody(conv);
}

// Gemmini cannot add a zero point after it rounds and clips only to [-128, 127].
// For some small scales it also has no scale that rounds as the model does. Runs
// the matmul or convolution once per store that coverWithShiftedStores picks, and
// combines the i8 results on Rocket. Each store serves one part of the range and
// looks up how far the output moves within that part, so the sum of the lookups is
// the output.
struct SplitInexactStorePattern final
	: OpInterfaceRewritePattern<linalg::LinalgOp> {
	using OpInterfaceRewritePattern::OpInterfaceRewritePattern;

	/// Every store repeats `op` and adds a lookup. More than this many cost more
	/// than running `op` once and an f32 requantization on Rocket.
	static int64_t getMaxStores(linalg::LinalgOp op) {
		constexpr int64_t kRequantCycles = 95, kLookUpCycles = 6;
		constexpr int64_t kMacsPerCycle = 256;
		auto weights = cast<ShapedType>(op.getDpsInputs()[1].getType());
		int64_t macsPerValue =
			weights.getNumElements() / weights.getShape().back();
		return (kRequantCycles * kMacsPerCycle + macsPerValue) /
			(kLookUpCycles * kMacsPerCycle + macsPerValue);
	}

	static std::optional<Int8Requant> matchRequant(linalg::LinalgOp op) {
		if (!isInt8Contraction(op) || op.hasDynamicShape())
			return std::nullopt;
		auto fill = op.getDpsInits()[0].getDefiningOp<linalg::FillOp>();
		if (!fill || !matchPattern(fill.getInputs()[0], m_Zero()))
			return std::nullopt;
		Value acc;
		if (isa<linalg::MatmulOp>(op))
			acc = getBiasedAccumulator(op);
		else if (auto conv = dyn_cast<linalg::GenericOp>(op.getOperation());
			conv && isInt8Conv(conv))
			acc = getConvLoopAccumulator(conv);
		return acc ? matchAnyInt8Requant(acc) : std::nullopt;
	}

	LogicalResult matchAndRewrite(
		linalg::LinalgOp op, PatternRewriter &rewriter) const override {
		std::optional<Int8Requant> requant = matchRequant(op);
		auto isInt8 = [](double v) {
			return v >= -128 && v <= 127 && v == std::floor(v);
		};
		if (!requant || !requant->mul.getType().isF32() ||
			!isInt8(requant->zeroPoint) || !isInt8(requant->low) ||
			!isInt8(requant->high) || requant->low >= requant->high ||
			(requant->zeroPoint == 0 && requant->low == -128 &&
				requant->high == 127 &&
				fitStoreScale(requant->scaleIn, requant->scaleOut)))
			return failure();
		int64_t zeroPoint = requant->zeroPoint;
		int64_t low = requant->low, high = requant->high;
		std::optional<SmallVector<ShiftedStore>> stores = coverWithShiftedStores(
			requant->scaleIn, requant->scaleOut, low - zeroPoint,
			high - zeroPoint, getMaxStores(op));
		if (!stores)
			return failure();
		FailureOr<Value> quantized =
			splitAfter(requant->getResult(), rewriter);
		if (failed(quantized))
			return failure();
		requant = matchRequant(op); // The split rebuilt the generic.

		SmallVector<Operation *> chain = {op};
		while (chain.back()->getResult(0) != *quantized)
			chain.push_back(*chain.back()->getResult(0).user_begin());
		Location loc = op.getLoc();
		rewriter.setInsertionPointAfterValue(*quantized);
		SmallVector<Value> results;
		for (const ShiftedStore &store : *stores) {
			IRMapping map;
			Value init = op.getDpsInits()[0];
			Value start = rewriter.create<arith::ConstantOp>(
				loc, rewriter.getI32IntegerAttr(store.biasShift));
			Value empty = init.getDefiningOp<linalg::FillOp>().getOutputs()[0];
			map.map(init,
				rewriter.create<linalg::FillOp>(loc, start, empty).getResult(0));
			auto constant = [&](double value) -> Value {
				return rewriter.create<arith::ConstantOp>(
					loc, rewriter.getF32FloatAttr(value));
			};
			Value zero = constant(0), min = constant(-128), max = constant(127);
			Value scale = constant(store.scale), one = constant(1);
			for (Operation *step : chain)
				rewriter.clone(*step, map);
			auto setConstant = [&](Operation *step, Value value) {
				map.lookup(step->getResult(0)).getDefiningOp()->setOperand(1, value);
			};
			setConstant(requant->mul, scale);
			if (requant->div)
				setConstant(requant->div, one);
			setConstant(requant->add, zero);
			setConstant(requant->max, min);
			setConstant(requant->min, max);
			// Combining the stores must not fuse into the dispatch of one of them.
			results.push_back(rewriter.create<IREE::TensorExt::ComputeBarrierStartOp>(
				loc, map.lookup(*quantized)));
		}

		auto type = cast<RankedTensorType>(quantized->getType());
		Value empty = rewriter.create<tensor::EmptyOp>(
			loc, type.getShape(), type.getElementType());
		SmallVector<AffineMap> maps(
			results.size() + 1, rewriter.getMultiDimIdentityMap(type.getRank()));
		SmallVector<utils::IteratorType> loops(
			type.getRank(), utils::IteratorType::parallel);
		auto getOutput = [&](int64_t rounded) {
			return std::min(std::max(rounded + zeroPoint, low), high);
		};
		SmallVector<Value> tables;
		int64_t start = low - zeroPoint;
		for (const ShiftedStore &store : *stores) {
			SmallVector<int8_t> entries;
			int64_t base = tables.empty() ? 0 : getOutput(start);
			for (int i = 0; i < 256; ++i) {
				int64_t rounded = static_cast<int8_t>(i) - store.shift;
				rounded = std::min(std::max(rounded, start), store.end);
				entries.push_back(getOutput(rounded) - base);
			}
			tables.push_back(createInt8Table(rewriter, loc, entries));
			start = store.end;
		}
		auto combined = rewriter.create<linalg::GenericOp>(loc, type, results,
			empty, maps, loops, [&](OpBuilder &b, Location l, ValueRange args) {
				Value sum;
				for (auto [i, table] : llvm::enumerate(tables)) {
					Value entry = lookUpInt8(b, l, table, args[i]);
					sum = sum ? b.create<arith::AddIOp>(l, sum, entry) : entry;
				}
				b.create<linalg::YieldOp>(l, sum);
			});
		rewriter.replaceAllUsesWith(*quantized, combined.getResult(0));
		return success();
	}
};

// Gemmini's convolution loop stores i8 and can apply a ReLU. Anything after that
// goes into a dispatch of its own, so that it does not cost the loop.
struct EndConvDispatchAtStorePattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp conv, PatternRewriter &rewriter) const override {
		std::optional<ConvStore> store =
			isInt8Conv(conv) ? matchConvLoop(conv) : std::nullopt;
		if (!store || endsConvDispatch(store->stored))
			return failure();
		FailureOr<Value> tensor = splitAfter(store->stored, rewriter);
		if (failed(tensor))
			return failure();
		rewriter.setInsertionPointAfterValue(*tensor);
		auto barrier = rewriter.create<IREE::TensorExt::ComputeBarrierStartOp>(
			conv.getLoc(), *tensor);
		rewriter.replaceAllUsesExcept(*tensor, barrier.getResult(), barrier);
		return success();
	}
};

static bool mayFoldIntoStore(Value product) {
	return getElementwiseUse(product) != nullptr;
}

struct ReadWindowsInPlacePattern final : OpRewritePattern<linalg::MatmulOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::MatmulOp matmul, PatternRewriter &rewriter) const override {
		if (!matmul.hasPureTensorSemantics() || matmul.hasUserDefinedMaps() ||
			!isInt8Contraction(matmul) || mayFoldIntoStore(matmul->getResult(0)))
			return failure();
		auto flat =
			matmul.getDpsInputs()[0].getDefiningOp<tensor::CollapseShapeOp>();
		auto gather =
			flat ? flat.getSrc().getDefiningOp<linalg::GenericOp>() : nullptr;
		if (!gather || !isZeroFilled(matmul.getDpsInits()[0]) ||
			gather.getNumDpsInputs() != 1 || gather.getNumDpsInits() != 1 ||
			gather.getNumParallelLoops() != gather.getNumLoops() ||
			gather.getBody()->getTerminator()->getOperand(0) !=
				gather.getBody()->getArgument(0))
			return failure();
		auto windowsType = cast<RankedTensorType>(flat.getSrc().getType());
		int64_t rank = windowsType.getRank(), pixels = rank - 3;
		SmallVector<AffineMap> maps = gather.getIndexingMapsArray();
		if ((rank != 5 && rank != 6) || !windowsType.hasStaticShape() ||
			!maps[1].isIdentity() ||
			flat.getReassociationIndices()[0].size() != pixels)
			return failure();

		MLIRContext *ctx = rewriter.getContext();
		const unsigned filterLoop = pixels, loopCount = rank + 1;
		auto loopRange = [&](unsigned begin, unsigned end) {
			SmallVector<AffineExpr> exprs;
			for (unsigned i = begin; i < end; ++i)
				exprs.push_back(getAffineDimExpr(i, ctx));
			return exprs;
		};
		SmallVector<AffineExpr> filterIndices = loopRange(filterLoop + 1, loopCount);
		filterIndices.push_back(getAffineDimExpr(filterLoop, ctx));
		AffineMap imageMap = maps[0].shiftDims(/*shift=*/1, /*offset=*/filterLoop);
		SmallVector<AffineMap> convMaps = {imageMap,
			AffineMap::get(loopCount, 0, filterIndices, ctx),
			AffineMap::get(loopCount, 0, loopRange(0, filterLoop + 1), ctx)};
		SmallVector<utils::IteratorType> loops(
			pixels + 1, utils::IteratorType::parallel);
		loops.append(3, utils::IteratorType::reduction);

		Location loc = matmul.getLoc();
		auto outType = cast<RankedTensorType>(matmul->getResult(0).getType());
		SmallVector<int64_t> filterShape(
			windowsType.getShape().drop_front(pixels));
		filterShape.push_back(outType.getDimSize(1));
		SmallVector<int64_t> outShape(windowsType.getShape().take_front(pixels));
		outShape.push_back(outType.getDimSize(1));
		Value filter = rewriter.create<tensor::ExpandShapeOp>(loc,
			RankedTensorType::get(filterShape, rewriter.getI8Type()),
			matmul.getDpsInputs()[1],
			SmallVector<ReassociationIndices>{{0, 1, 2}, {3}});
		Value empty = rewriter.create<tensor::EmptyOp>(
			loc, outShape, rewriter.getI32Type());
		Value zero = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI32IntegerAttr(0));
		Value zeros =
			rewriter.create<linalg::FillOp>(loc, zero, empty).getResult(0);
		auto conv = rewriter.create<linalg::GenericOp>(loc, zeros.getType(),
			ValueRange{gather.getDpsInputs()[0], filter}, zeros, convMaps, loops,
			[](OpBuilder &b, Location l, ValueRange args) {
				Value x = b.create<arith::ExtSIOp>(l, b.getI32Type(), args[0]);
				Value w = b.create<arith::ExtSIOp>(l, b.getI32Type(), args[1]);
				Value product = b.create<arith::MulIOp>(l, x, w);
				b.create<linalg::YieldOp>(
					l, b.create<arith::AddIOp>(l, args[2], product).getResult());
			});
		if (!matchWindowedMatmul(conv)) {
			for (Value v : {conv.getResult(0), zeros, zero, empty, filter})
				rewriter.eraseOp(v.getDefiningOp());
			return failure();
		}
		SmallVector<ReassociationIndices> flatPixels(2);
		for (int64_t i = 0; i < pixels; ++i)
			flatPixels[0].push_back(i);
		flatPixels[1].push_back(pixels);
		rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
			matmul, outType, conv.getResult(0), flatPixels);
		return success();
	}
};

// An fp32 convolution runs on Rocket and would jump a whole row of filters
// between multiplies.
struct GatherConvWindowsToMatmulPattern final
	: OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp conv, PatternRewriter &rewriter) const override {
		if (!conv.hasPureTensorSemantics() || conv.getNumLoops() != 6 ||
			conv.getNumDpsInputs() != 2 || conv.getNumDpsInits() != 1)
			return failure();
		auto parallel = utils::IteratorType::parallel;
		auto reduction = utils::IteratorType::reduction;
		if (conv.getIteratorTypesArray() !=
			SmallVector<utils::IteratorType>{parallel, parallel, parallel,
				reduction, reduction, reduction})
			return failure();
		Value feat = conv.getDpsInputs()[0], weight = conv.getDpsInputs()[1];
		auto featType = dyn_cast<RankedTensorType>(feat.getType());
		auto weightType = dyn_cast<RankedTensorType>(weight.getType());
		auto outType =
			dyn_cast<RankedTensorType>(conv.getDpsInits()[0].getType());
		if (!featType || !weightType || !outType || !featType.hasStaticShape() ||
			!weightType.hasStaticShape() || !outType.hasStaticShape())
			return failure();
		std::optional<ConvStore> store =
			isInt8Conv(conv) ? matchConvLoop(conv) : std::nullopt;
		bool isInt8 = isInt8Conv(conv) &&
			!(store && endsConvDispatch(store->stored));
		bool isFloat = weightType.getElementType().isF32() &&
			outType.getElementType().isF32() && isFloatMulAccBody(conv);
		if (!isInt8 && !isFloat)
			return failure();
		if (isInt8 && !mayFoldIntoStore(conv.getResult(0)) &&
			isZeroFilled(conv.getDpsInits()[0]) && matchWindowedMatmul(conv))
			return failure();

		MLIRContext *ctx = rewriter.getContext();
		AffineExpr h, w, f, y, x, c;
		bindDims(ctx, h, w, f, y, x, c);
		SmallVector<AffineMap> maps = conv.getIndexingMapsArray();
		if (maps[1] != AffineMap::get(6, 0, {y, x, c, f}, ctx) ||
			maps[2] != AffineMap::get(6, 0, {h, w, f}, ctx))
			return failure();

		SmallVector<AffineExpr> toWindow = {getAffineDimExpr(0, ctx),
			getAffineDimExpr(1, ctx), getAffineConstantExpr(0, ctx),
			getAffineDimExpr(2, ctx), getAffineDimExpr(3, ctx),
			getAffineDimExpr(4, ctx)};
		AffineMap windowMap = maps[0].replaceDimsAndSymbols(toWindow, {}, 5, 0);
		int64_t H = outType.getDimSize(0), W = outType.getDimSize(1);
		SmallVector<int64_t> windowShape = {H, W};
		llvm::append_range(windowShape, weightType.getShape().drop_back());

		Location loc = conv.getLoc();
		Value empty = rewriter.create<tensor::EmptyOp>(
			loc, windowShape, weightType.getElementType());
		SmallVector<AffineMap> copyMaps{
			windowMap, rewriter.getMultiDimIdentityMap(5)};
		SmallVector<utils::IteratorType> copyLoops(5, parallel);
		Value windows = rewriter
							.create<linalg::GenericOp>(loc, empty.getType(),
								feat, empty, copyMaps, copyLoops,
								[](OpBuilder &b, Location l, ValueRange args) {
									Value v = args[0];
									if (v.getType() != args[1].getType())
										v = b.create<arith::ExtFOp>(
											l, args[1].getType(), v);
									b.create<linalg::YieldOp>(l, v);
								})
							.getResult(0);
		SmallVector<ReassociationIndices> pixels = {{0, 1}, {2}};
		Value lhs = rewriter.create<tensor::CollapseShapeOp>(
			loc, windows, SmallVector<ReassociationIndices>{{0, 1}, {2, 3, 4}});
		Value rhs = rewriter.create<tensor::CollapseShapeOp>(
			loc, weight, SmallVector<ReassociationIndices>{{0, 1, 2}, {3}});
		Value init = rewriter.create<tensor::CollapseShapeOp>(
			loc, conv.getDpsInits()[0], pixels);
		Value product = rewriter
							.create<linalg::MatmulOp>(
								loc, init.getType(), ValueRange{lhs, rhs}, init)
							->getResult(0);
		rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
			conv, outType, product, pixels);
		return success();
	}
};

struct SplitBatchMatmulPattern final
	: OpRewritePattern<linalg::BatchMatmulOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::BatchMatmulOp batched, PatternRewriter &rewriter) const override {
		if (!batched.hasPureTensorSemantics() ||
			batched.hasUserDefinedMaps())
			return failure();
		SmallVector<Value> operands = {batched.getDpsInputs()[0],
			batched.getDpsInputs()[1], batched.getDpsInits()[0]};
		for (Value operand : operands) {
			auto type = cast<RankedTensorType>(operand.getType());
			unsigned width = operand == operands[2] ? 32 : 8;
			if (!type.hasStaticShape() || !type.getElementType().isInteger(width))
				return failure();
		}
		if (fitsBatchLoop(cast<ShapedType>(operands[2].getType())))
			return failure();

		Location loc = batched.getLoc();
		Attribute zero = rewriter.getIndexAttr(0), one = rewriter.getIndexAttr(1);
		auto outType = cast<RankedTensorType>(operands[2].getType());
		Value result = operands[2];
		for (int64_t batch = 0; batch < outType.getDimSize(0); ++batch) {
			SmallVector<OpFoldResult> offsets = {
				rewriter.getIndexAttr(batch), zero, zero};
			SmallVector<OpFoldResult> strides(3, one);
			auto getSizes = [&](RankedTensorType type) {
				return SmallVector<OpFoldResult>{one,
					rewriter.getIndexAttr(type.getDimSize(1)),
					rewriter.getIndexAttr(type.getDimSize(2))};
			};
			SmallVector<Value> slices;
			for (Value operand : operands) {
				auto type = cast<RankedTensorType>(operand.getType());
				auto sliceType = RankedTensorType::get(
					type.getShape().drop_front(), type.getElementType());
				slices.push_back(rewriter.create<tensor::ExtractSliceOp>(loc,
					sliceType, operand, offsets, getSizes(type), strides));
			}
			Value product = rewriter
								.create<linalg::MatmulOp>(loc,
									slices[2].getType(),
									ValueRange{slices[0], slices[1]}, slices[2])
								->getResult(0);
			result = rewriter.create<tensor::InsertSliceOp>(
				loc, product, result, offsets, getSizes(outType), strides);
		}
		rewriter.replaceOp(batched, result);
		return success();
	}
};

// Some frontends unroll a batch matmul into one matmul per batch. IREE would
// then dispatch each of them separately.
struct MergeUnrolledBatchMatmulPattern final
	: OpRewritePattern<tensor::InsertSliceOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		tensor::InsertSliceOp last, PatternRewriter &rewriter) const override {
		RankedTensorType outType = last.getDestType();
		if (!fitsBatchLoop(outType) || !outType.getElementType().isInteger(32))
			return failure();
		int64_t batches = outType.getDimSize(0);
		llvm::SmallBitVector seen(batches);
		Value lhs, rhs, start;
		Value dest = last.getResult();
		for (int64_t i = 0; i < batches; ++i) {
			auto insert = dest.getDefiningOp<tensor::InsertSliceOp>();
			if (!insert || (insert != last && !insert->hasOneUse()))
				return failure();
			std::optional<int64_t> batch = getBatch(insert, outType);
			auto product = insert.getSource().getDefiningOp<linalg::MatmulOp>();
			if (!batch || seen.test(*batch) || !product || !product->hasOneUse() ||
				product.hasUserDefinedMaps())
				return failure();
			seen.set(*batch);
			auto fill =
				product.getDpsInits()[0].getDefiningOp<linalg::FillOp>();
			if (!fill || !takeSame(start, fill.getInputs()[0]) ||
				!takeBatch(lhs, product.getDpsInputs()[0], *batch, batches) ||
				!takeBatch(rhs, product.getDpsInputs()[1], *batch, batches))
				return failure();
			dest = insert.getDest();
		}

		Location loc = last.getLoc();
		Value empty = rewriter.create<tensor::EmptyOp>(
			loc, outType.getShape(), outType.getElementType());
		Value init =
			rewriter.create<linalg::FillOp>(loc, start, empty).getResult(0);
		rewriter.replaceOpWithNewOp<linalg::BatchMatmulOp>(
			last, outType, ValueRange{lhs, rhs}, init);
		return success();
	}

  private:
	static bool takeSame(Value &known, Value value) {
		if (!known)
			known = value;
		return known == value;
	}

	template <typename SliceOp>
	static std::optional<int64_t> getBatch(
		SliceOp slice, RankedTensorType whole) {
		SmallVector<int64_t> sizes(whole.getShape());
		sizes[0] = 1;
		if (!slice.hasUnitStride() || slice.getStaticSizes() != ArrayRef(sizes))
			return std::nullopt;
		ArrayRef<int64_t> offsets = slice.getStaticOffsets();
		if (ShapedType::isDynamic(offsets[0]) || offsets[1] != 0 ||
			offsets[2] != 0)
			return std::nullopt;
		return offsets[0];
	}

	static bool takeBatch(
		Value &known, Value operand, int64_t batch, int64_t batches) {
		auto slice = operand.getDefiningOp<tensor::ExtractSliceOp>();
		if (!slice || !slice.getSourceType().getElementType().isInteger(8) ||
			slice.getSourceType().getRank() != 3 ||
			!slice.getSourceType().hasStaticShape() ||
			slice.getSourceType().getDimSize(0) != batches ||
			getBatch(slice, slice.getSourceType()) != batch)
			return false;
		return takeSame(known, slice.getSource());
	}
};

// torch.bmm arrives as a linalg.generic.
struct NameBatchMatmulPattern final : OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp op, PatternRewriter &rewriter) const override {
		if (!op.hasPureTensorSemantics() || op.getNumLoops() != 4 ||
			!linalg::isaContractionOpInterface(op) ||
			!isa<IntegerType>(getElementTypeOrSelf(op.getResult(0))) ||
			llvm::any_of(*op.getBody(), llvm::IsaPred<arith::ExtUIOp>))
			return failure();
		AffineExpr b, m, n, k;
		bindDims(getContext(), b, m, n, k);
		SmallVector<AffineMap> maps;
		for (auto [row, column] :
			{std::pair(m, k), std::pair(k, n), std::pair(m, n)})
			maps.push_back(
				AffineMap::get(4, 0, {b, row, column}, getContext()));
		if (op.getIndexingMapsArray() != maps)
			return failure();
		rewriter.replaceOpWithNewOp<linalg::BatchMatmulOp>(
			op, op.getResultTypes(), op.getDpsInputs(), op.getDpsInits());
		return success();
	}
};

struct SumToMatmulPattern final : OpInterfaceRewritePattern<linalg::LinalgOp> {
	using OpInterfaceRewritePattern::OpInterfaceRewritePattern;

	static constexpr int64_t kMaxCountedIterations = 1 << 24;

	static constexpr int64_t kDim = 16;

	// Rough cycles for an MxK by KxN product: each block of weights takes kDim
	// cycles to load and at least kDim to use, and the operands arrive at kDim
	// bytes per cycle.
	static int64_t matmulCycles(int64_t m, int64_t k, int64_t n) {
		int64_t weightBlocks = llvm::divideCeil(k, kDim) * llvm::divideCeil(n, kDim);
		return weightBlocks * (kDim + llvm::alignTo(m, kDim)) +
			(m * k + k * n) / kDim;
	}
	static constexpr int64_t kScalarCyclesPerElement = 4;

	static bool isSumBody(linalg::LinalgOp op) {
		Block &body = *op.getBlock();
		auto add =
			body.getTerminator()->getOperand(0).getDefiningOp<arith::AddIOp>();
		if (!add)
			return false;
		BlockArgument total = body.getArguments().back();
		Value other = add.getLhs() == total ? add.getRhs()
			: add.getRhs() == total			? add.getLhs()
											: Value();
		auto extend = other ? other.getDefiningOp<arith::ExtSIOp>() : nullptr;
		return extend && extend.getIn() == body.getArgument(0) &&
			llvm::all_of(body.getArguments().drop_front().drop_back(),
				[](BlockArgument arg) { return arg.use_empty(); });
	}

	LogicalResult matchAndRewrite(
		linalg::LinalgOp op, PatternRewriter &rewriter) const override {
		if (!op.hasPureTensorSemantics() || op.hasDynamicShape() ||
			op.getNumDpsInputs() == 0 || op.getNumDpsInits() != 1 ||
			op.getNumReductionLoops() == 0)
			return failure();
		Value input = op.getDpsInputs()[0], init = op.getDpsInits()[0];
		auto inType = dyn_cast<RankedTensorType>(input.getType());
		auto outType = cast<RankedTensorType>(init.getType());
		if (!inType || !inType.getElementType().isInteger(8) ||
			!outType.getElementType().isInteger(32) || !isSumBody(op))
			return failure();
		AffineMap inMap = op.getMatchingIndexingMap(op.getDpsInputOperand(0));
		AffineMap outMap = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
		SmallVector<int64_t> ranges = op.getStaticLoopRanges();
		if (!outMap.isProjectedPermutation())
			return failure();

		auto keptLoop = [&](AffineExpr in, int64_t size, AffineExpr out) {
			auto loop = dyn_cast<AffineDimExpr>(in);
			return loop && in == out && size == ranges[loop.getPosition()] &&
				llvm::count_if(inMap.getResults(), [&](AffineExpr e) {
					return e.isFunctionOfDim(loop.getPosition());
				}) == 1;
		};
		ArrayRef<int64_t> inShape = inType.getShape(), outShape = outType.getShape();
		auto matchKept = [&](bool leading, SmallVector<unsigned> &loops) {
			int64_t in = 0, out = 0, inRank = inShape.size(), outRank = outShape.size();
			auto at = [&](int64_t i, int64_t rank) {
				return leading ? i : rank - 1 - i;
			};
			while (true) {
				while (in < inRank && inShape[at(in, inRank)] == 1)
					++in;
				while (out < outRank && outShape[at(out, outRank)] == 1)
					++out;
				if (in == inRank || out == outRank)
					break;
				unsigned i = at(in, inRank), o = at(out, outRank);
				if (!keptLoop(inMap.getResult(i), inShape[i], outMap.getResult(o)))
					break;
				loops.push_back(cast<AffineDimExpr>(inMap.getResult(i)).getPosition());
				++in, ++out;
			}
			return std::make_pair(in, out);
		};
		auto extent = [&](ArrayRef<unsigned> loops) {
			int64_t size = 1;
			for (unsigned loop : loops)
				size *= ranges[loop];
			return size;
		};
		SmallVector<unsigned> leadingLoops, trailingLoops;
		auto leading = matchKept(true, leadingLoops);
		auto trailing = matchKept(false, trailingLoops);
		bool keptFirst = extent(leadingLoops) >= extent(trailingLoops);
		ArrayRef<unsigned> kept = keptFirst ? leadingLoops : trailingLoops;
		int64_t inSplit = keptFirst ? leading.first : inShape.size() - trailing.first;
		int64_t outSplit =
			keptFirst ? leading.second : outShape.size() - trailing.second;

		auto product = [](ArrayRef<int64_t> v) {
			return std::accumulate(
				v.begin(), v.end(), int64_t{1}, std::multiplies<>());
		};
		int64_t inHead = product(inShape.take_front(inSplit));
		int64_t inTail = product(inShape.drop_front(inSplit));
		int64_t outHead = product(outShape.take_front(outSplit));
		int64_t outTail = product(outShape.drop_front(outSplit));
		int64_t keep = keptFirst ? inHead : inTail;
		int64_t from = keptFirst ? inTail : inHead;
		int64_t to = keptFirst ? outTail : outHead;

		SmallVector<int64_t> counted = ranges;
		for (unsigned loop : kept)
			counted[loop] = 1;
		int64_t iterations = product(counted);
		int64_t cycles = keptFirst ? matmulCycles(keep, from, to)
								   : matmulCycles(to, from, keep);
		if (iterations > kMaxCountedIterations ||
			cycles > iterations * keep * kScalarCyclesPerElement)
			return failure();

		SmallVector<int8_t> counts(from * to, 0);
		SmallVector<int64_t> loops(ranges.size(), 0);
		auto linearize = [](ArrayRef<int64_t> index, ArrayRef<int64_t> shape) {
			int64_t flat = 0;
			for (auto [i, size] : llvm::zip_equal(index, shape))
				flat = flat * size + i;
			return flat;
		};
		for (int64_t n = 0; n < iterations; ++n) {
			for (int64_t rest = n, i = ranges.size() - 1; i >= 0; --i) {
				loops[i] = rest % counted[i];
				rest /= counted[i];
			}
			int64_t r = linearize(inMap.compose(loops), inShape);
			int64_t o = linearize(outMap.compose(loops), outShape);
			if (!keptFirst) {
				r /= inTail;
				o /= outTail;
			}
			int8_t &count = counts[keptFirst ? r * to + o : o * from + r];
			if (count == 127)
				return failure();
			++count;
		}

		Location loc = op.getLoc();
		Type i8 = inType.getElementType();
		auto flatten = [&](Value value, int64_t rows, int64_t cols) -> Value {
			auto type = cast<RankedTensorType>(value.getType());
			auto flat = RankedTensorType::get({rows * cols}, type.getElementType());
			if (type.getRank() != 1) {
				SmallVector<ReassociationIndices> all;
				if (type.getRank() > 0)
					all.push_back(llvm::to_vector(llvm::seq<int64_t>(type.getRank())));
				value = type.getRank() == 0
					? rewriter.create<tensor::ExpandShapeOp>(loc, flat, value, all)
						  .getResult()
					: rewriter.create<tensor::CollapseShapeOp>(loc, flat, value, all)
						  .getResult();
			}
			return rewriter.create<tensor::ExpandShapeOp>(loc,
				RankedTensorType::get({rows, cols}, type.getElementType()), value,
				ArrayRef<ReassociationIndices>{{0, 1}});
		};
		auto countsType = RankedTensorType::get(
			keptFirst ? ArrayRef<int64_t>{from, to} : ArrayRef<int64_t>{to, from},
			i8);
		Value matrix = rewriter.create<arith::ConstantOp>(
			loc, DenseElementsAttr::get(countsType, ArrayRef<int8_t>(counts)));
		Value data = keptFirst ? flatten(input, keep, from)
							   : flatten(input, from, keep);
		Value start = keptFirst ? flatten(init, keep, to) : flatten(init, to, keep);
		Value sums = rewriter
						 .create<linalg::MatmulOp>(loc, start.getType(),
							 keptFirst ? ValueRange{data, matrix}
									   : ValueRange{matrix, data},
							 start)
						 ->getResult(0);

		auto flat = RankedTensorType::get({keep * to}, outType.getElementType());
		Value result = rewriter.create<tensor::CollapseShapeOp>(
			loc, flat, sums, ArrayRef<ReassociationIndices>{{0, 1}});
		if (outType.getRank() != 1) {
			SmallVector<ReassociationIndices> all;
			if (outType.getRank() > 0)
				all.push_back(
					llvm::to_vector(llvm::seq<int64_t>(outType.getRank())));
			result = outType.getRank() == 0
				? rewriter.create<tensor::CollapseShapeOp>(loc, outType, result, all)
					  .getResult()
				: rewriter.create<tensor::ExpandShapeOp>(loc, outType, result, all)
					  .getResult();
		}
		rewriter.replaceOp(op, result);
		return success();
	}
};

/// Merges the steps of an int8 sum into one op. Frontends write the widening,
/// the addition, the clip and the narrowing as an op each.
static void fuseInt8SumSteps(FunctionOpInterface func) {
	SetVector<linalg::GenericOp> generics;
	func.walk([&](linalg::GenericOp op) {
		if (op.hasPureTensorSemantics() && op.getNumResults() == 1 &&
			op.getNumLoops() == op.getNumParallelLoops())
			generics.insert(op);
	});
	IRRewriter rewriter(func.getContext());
	while (!generics.empty()) {
		linalg::GenericOp last = generics.pop_back_val();
		if (matchInt8Sum(last))
			continue;
		// An i8 value between two steps is a rounding that must stay.
		SetVector<Operation *> steps;
		steps.insert(last);
		for (unsigned i = 0; i < steps.size(); ++i)
			for (OpOperand *input :
				cast<linalg::GenericOp>(steps[i]).getDpsInputOperands()) {
				auto step = input->get().getDefiningOp<linalg::GenericOp>();
				if (step && generics.contains(step) &&
					step->getBlock() == last->getBlock() &&
					!getElementTypeOrSelf(input->get()).isInteger(8) &&
					linalg::areElementwiseOpsFusable(input) &&
					llvm::all_of(step->getUsers(),
						[&](Operation *user) { return steps.contains(user); }))
					steps.insert(step);
			}
		if (steps.size() == 1)
			continue;

		// Fuse a copy, so that a chain that is not a sum stays as it was.
		rewriter.setInsertionPoint(last);
		SmallVector<Operation *> ordered = steps.takeVector();
		llvm::sort(ordered,
			[](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
		IRMapping copies;
		for (Operation *step : ordered)
			rewriter.clone(*step, copies);
		auto fused =
			cast<linalg::GenericOp>(copies.lookup(last.getOperation()));
		// Going backwards, each step's only reader has already been fused.
		SmallVector<Operation *> leftover;
		for (Operation *step : llvm::reverse(ArrayRef(ordered).drop_back())) {
			Operation *copy = copies.lookup(step);
			SmallVector<OpOperand *> inputs = fused.getDpsInputOperands();
			auto input = llvm::find_if(inputs, [&](OpOperand *input) {
				return input->get().getDefiningOp() == copy;
			});
			FailureOr<linalg::ElementwiseOpFusionResult> result = failure();
			if (input != inputs.end())
				result = linalg::fuseElementwiseOps(rewriter, *input);
			if (succeeded(result)) {
				rewriter.eraseOp(fused);
				fused = cast<linalg::GenericOp>(result->fusedOp);
			}
			if (copy->use_empty())
				rewriter.eraseOp(copy);
			else
				leftover.push_back(copy);
		}
		bool isSum = matchInt8Sum(fused).has_value();
		if (isSum)
			rewriter.replaceAllUsesWith(last.getResult(0), fused.getResult(0));
		else
			rewriter.eraseOp(fused);
		for (Operation *copy : leftover)
			rewriter.eraseOp(copy);
		if (!isSum)
			continue;
		for (Operation *step : llvm::reverse(ordered)) {
			generics.remove(cast<linalg::GenericOp>(step));
			rewriter.eraseOp(step);
		}
	}
}

struct FlattenInt8SumPattern final : OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp op, PatternRewriter &rewriter) const override {
		if (!op.hasPureTensorSemantics() || op.getNumLoops() < 2 ||
			!llvm::all_of(op.getIndexingMapsArray(),
				[](AffineMap map) { return map.isIdentity(); }) ||
			!isStandaloneInt8Sum(op))
			return failure();
		Location loc = op.getLoc();
		SmallVector<ReassociationIndices> all{
			llvm::to_vector(llvm::seq<int64_t>(op.getNumLoops()))};
		// IREE otherwise moves the reshapes into the sum, which drops its
		// compilation info.
		SmallVector<Value> flat;
		for (Value operand : op->getOperands())
			flat.push_back(
				rewriter.create<tensor::CollapseShapeOp>(loc, operand, all));
		for (Value &input : MutableArrayRef(flat).drop_back())
			input = rewriter.create<IREE::TensorExt::ComputeBarrierStartOp>(
				loc, input);
		SmallVector<AffineMap> maps(
			flat.size(), rewriter.getMultiDimIdentityMap(1));
		auto sum = rewriter.create<linalg::GenericOp>(loc, flat.back().getType(),
			ArrayRef(flat).drop_back(), flat.back(), maps,
			ArrayRef{utils::IteratorType::parallel});
		rewriter.inlineRegionBefore(
			op.getRegion(), sum.getRegion(), sum.getRegion().begin());
		Value ended = rewriter.create<IREE::TensorExt::ComputeBarrierEndOp>(
			loc, sum.getResult(0));
		rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
			op, op->getResult(0).getType(), ended, all);
		return success();
	}
};

// Each inner-loop step of an fp32 matmul on Rocket otherwise jumps a full weight
// row and misses the cache.
struct TransposeFloatWeightsPattern final
	: OpInterfaceRewritePattern<linalg::LinalgOp> {
	using OpInterfaceRewritePattern::OpInterfaceRewritePattern;

	static constexpr int64_t kMinColumns = 256;

	LogicalResult matchAndRewrite(
		linalg::LinalgOp op, PatternRewriter &rewriter) const override {
		auto batched = dyn_cast<linalg::BatchMatmulOp>(op.getOperation());
		auto plain = dyn_cast<linalg::MatmulOp>(op.getOperation());
		if (!op.hasPureTensorSemantics() || (!batched && !plain) ||
			(batched && batched.hasUserDefinedMaps()) ||
			(plain && plain.hasUserDefinedMaps()))
			return failure();
		Value lhs = op.getDpsInputs()[0], rhs = op.getDpsInputs()[1];
		Value init = op.getDpsInits()[0];
		auto rhsType = cast<RankedTensorType>(rhs.getType());
		auto outType = cast<RankedTensorType>(init.getType());
		if (!rhsType.hasStaticShape() || !outType.hasStaticShape() ||
			!rhsType.getElementType().isF32() ||
			!outType.getElementType().isF32() ||
			rhsType.getShape().back() < kMinColumns ||
			!cast<RankedTensorType>(lhs.getType()).getElementType().isF32() ||
			(batched && outType.getDimSize(0) != 1) || !isConstantData(rhs))
			return failure();

		Location loc = op.getLoc();
		SmallVector<ReassociationIndices> dropBatch = {{0, 1}, {2}};
		auto flatten = [&](Value v) -> Value {
			return batched ? rewriter.create<tensor::CollapseShapeOp>(
								 loc, v, dropBatch)
						   : v;
		};
		lhs = flatten(lhs);
		rhs = flatten(rhs);
		Value out = flatten(init);
		ArrayRef<int64_t> shape = cast<RankedTensorType>(rhs.getType()).getShape();
		Value empty = rewriter.create<tensor::EmptyOp>(
			loc, ArrayRef{shape[1], shape[0]}, rewriter.getF32Type());
		Value byRow = rewriter
						  .create<linalg::TransposeOp>(
							  loc, rhs, empty, ArrayRef<int64_t>{1, 0})
						  ->getResult(0);
		AffineExpr m, n, k;
		bindDims(rewriter.getContext(), m, n, k);
		SmallVector<AffineMap> maps;
		for (auto [row, column] : {std::pair(m, k), std::pair(n, k), std::pair(m, n)})
			maps.push_back(AffineMap::get(3, 0, {row, column}, rewriter.getContext()));
		auto product = rewriter.create<linalg::GenericOp>(loc, out.getType(),
			ValueRange{lhs, byRow}, out, maps,
			ArrayRef{utils::IteratorType::parallel, utils::IteratorType::parallel,
				utils::IteratorType::reduction},
			[](OpBuilder &b, Location loc, ValueRange args) {
				Value mul = b.create<arith::MulFOp>(loc, args[0], args[1]);
				Value sum = b.create<arith::AddFOp>(loc, args[2], mul);
				b.create<linalg::YieldOp>(loc, sum);
			});
		if (batched)
			rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
				op, outType, product.getResult(0), dropBatch);
		else
			rewriter.replaceOp(op, product);
		return success();
	}

  private:
	static bool isConstantData(Value v) {
		while (Operation *def = v.getDefiningOp()) {
			if (matchPattern(v, m_Constant()) ||
				isa<IREE::Util::GlobalLoadOpInterface>(def))
				return true;
			if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
					linalg::TransposeOp, linalg::BroadcastOp>(def))
				return false;
			v = def->getOperand(0);
		}
		return false;
	}
};

static Value castToWords(OpBuilder &b, Location loc, Value v) {
	auto type = cast<RankedTensorType>(v.getType());
	SmallVector<int64_t> shape(type.getShape());
	shape.back() /= 8;
	return b.create<IREE::TensorExt::BitCastOp>(
		loc, RankedTensorType::get(shape, b.getI64Type()), v, ValueRange{});
}
static Value castFromWords(OpBuilder &b, Location loc, Value v, Type type) {
	return b.create<IREE::TensorExt::BitCastOp>(loc, type, v, ValueRange{});
}
static bool hasWordRows(Value v) {
	auto type = dyn_cast<RankedTensorType>(v.getType());
	return type && type.getRank() > 0 && type.hasStaticShape() &&
		type.getElementType().isInteger(8) && type.getShape().back() % 8 == 0;
}

// Rocket has no vector unit, so an i8 copy moves one byte per load and store.
struct GatherInt8AsWordsPattern final : OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp op, PatternRewriter &rewriter) const override {
		if (!op.hasPureTensorSemantics() || op.getNumDpsInputs() != 1 ||
			op.getNumDpsInits() != 1 ||
			op.getNumParallelLoops() != op.getNumLoops() ||
			op.getBody()->getTerminator()->getOperand(0) !=
				op.getBody()->getArgument(0) ||
			!op.getDpsInits()[0].getDefiningOp<tensor::EmptyOp>())
			return failure();
		Value in = op.getDpsInputs()[0], result = op.getResult(0);
		SmallVector<AffineMap> maps = op.getIndexingMapsArray();
		unsigned last = op.getNumLoops() - 1;
		if (!hasWordRows(in) || !hasWordRows(result) || !maps[1].isIdentity() ||
			maps[0].getResults().back() != getAffineDimExpr(last, op.getContext()) ||
			llvm::any_of(maps[0].getResults().drop_back(),
				[&](AffineExpr e) { return e.isFunctionOfDim(last); }) ||
			cast<RankedTensorType>(in.getType()).getShape().back() !=
				cast<RankedTensorType>(result.getType()).getShape().back())
			return failure();
		Location loc = op.getLoc();
		Value words = castToWords(rewriter, loc, in);
		SmallVector<int64_t> shape(
			cast<RankedTensorType>(result.getType()).getShape());
		shape.back() /= 8;
		Value empty = rewriter.create<tensor::EmptyOp>(
			loc, shape, rewriter.getI64Type());
		auto copy = rewriter.create<linalg::GenericOp>(loc, empty.getType(), words,
			empty, maps, op.getIteratorTypesArray(),
			[](OpBuilder &b, Location l, ValueRange args) {
				b.create<linalg::YieldOp>(l, args[0]);
			});
		rewriter.replaceOp(op,
			castFromWords(rewriter, loc, copy.getResult(0), result.getType()));
		return success();
	}
};

static bool padsRowsWithZeros(tensor::PadOp op) {
	Value fill = op.getConstantPaddingValue();
	return fill && matchPattern(fill, m_Zero()) && hasWordRows(op.getSource()) &&
		hasWordRows(op.getResult()) && op.getStaticLow().back() == 0 &&
		op.getStaticHigh().back() == 0;
}

struct PadInt8OnGemminiPattern final : OpRewritePattern<tensor::PadOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		tensor::PadOp op, PatternRewriter &rewriter) const override {
		RankedTensorType type = op.getSourceType(), padded = op.getResultType();
		int64_t rank = type.getRank(), row = rank - 3, column = rank - 2;
		if (!padsRowsWithZeros(op) || (rank != 3 && rank != 4) ||
			llvm::any_of(op.getStaticLow(), ShapedType::isDynamic) ||
			(rank == 4 && type.getDimSize(0) != padded.getDimSize(0)))
			return failure();
		Location loc = op.getLoc();
		ArrayRef<int64_t> low = op.getStaticLow();
		Value source = rewriter.create<IREE::TensorExt::ComputeBarrierStartOp>(
			loc, op.getSource());
		// One loop over the whole output, because IREE would collapse several and
		// drop the attributes.
		Value empty = rewriter.create<tensor::EmptyOp>(
			loc, padded.getNumElements(), padded.getElementType());
		auto pad = rewriter.create<linalg::GenericOp>(loc, empty.getType(),
			ValueRange{}, empty, rewriter.getMultiDimIdentityMap(1),
			utils::IteratorType::parallel,
			[&](OpBuilder &b, Location l, ValueRange) {
				auto index = [&](int64_t v) -> Value {
					return b.create<arith::ConstantIndexOp>(l, v);
				};
				Value inside = b.create<arith::ConstantIntOp>(l, 1, 1);
				Value rest = b.create<linalg::IndexOp>(l, 0);
				SmallVector<Value> at(rank);
				for (int64_t i = rank - 1; i >= 0; --i) {
					Value size = index(padded.getDimSize(i));
					Value shifted = b.create<arith::SubIOp>(l,
						b.create<arith::RemUIOp>(l, rest, size), index(low[i]));
					rest = b.create<arith::DivUIOp>(l, rest, size);
					Value fits = b.create<arith::CmpIOp>(l,
						arith::CmpIPredicate::ult, shifted,
						index(type.getDimSize(i)));
					inside = b.create<arith::AndIOp>(l, inside, fits);
					at[i] = b.create<arith::SelectOp>(l, fits, shifted, index(0));
				}
				Value x = b.create<tensor::ExtractOp>(l, source, at);
				Value zero =
					b.create<arith::ConstantOp>(l, b.getI8IntegerAttr(0));
				b.create<linalg::YieldOp>(l,
					b.create<arith::SelectOp>(l, inside, x, zero).getResult());
			});
		pad->setAttr(kZeroPadAttr,
			rewriter.getDenseI64ArrayAttr({low[row], low[column],
				padded.getDimSize(row), padded.getDimSize(column)}));
		Value ended = rewriter.create<IREE::TensorExt::ComputeBarrierEndOp>(
			loc, pad.getResult(0));
		SmallVector<ReassociationIndices> all{
			llvm::to_vector(llvm::seq<int64_t>(rank))};
		rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
			op, padded, ended, all);
		return success();
	}
};

struct PadInt8AsWordsPattern final : OpRewritePattern<tensor::PadOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		tensor::PadOp op, PatternRewriter &rewriter) const override {
		if (!padsRowsWithZeros(op))
			return failure();
		Location loc = op.getLoc();
		Value words = castToWords(rewriter, loc, op.getSource());
		SmallVector<int64_t> shape(op.getResultType().getShape());
		shape.back() /= 8;
		Value zero = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI64IntegerAttr(0));
		Value padded = rewriter.create<tensor::PadOp>(loc,
			RankedTensorType::get(shape, rewriter.getI64Type()), words,
			op.getMixedLowPad(), op.getMixedHighPad(), zero);
		rewriter.replaceOp(
			op, castFromWords(rewriter, loc, padded, op.getResultType()));
		return success();
	}
};

// The upstream folder declines when the conversion is inexact, which leaves f64
// quantization scales in the IR.
struct FoldInexactTruncFConstant final : OpRewritePattern<arith::TruncFOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		arith::TruncFOp op, PatternRewriter &rewriter) const override {
		FloatAttr source;
		auto type = dyn_cast<FloatType>(op.getType());
		if (!type || op.getRoundingmode() ||
			!matchPattern(op.getIn(), m_Constant(&source)))
			return failure();
		APFloat value = source.getValue();
		bool losesInfo;
		value.convert(type.getFloatSemantics(), APFloat::rmNearestTiesToEven,
			&losesInfo);
		rewriter.replaceOpWithNewOp<arith::ConstantOp>(
			op, rewriter.getFloatAttr(type, value));
		return success();
	}
};

struct GemminiPreprocessPass final
	: public impl::GemminiPreprocessPassBase<GemminiPreprocessPass> {
	void getDependentDialects(DialectRegistry &registry) const override {
		impl::GemminiPreprocessPassBase<
			GemminiPreprocessPass>::getDependentDialects(registry);
		registry.insert<IREE::TensorExt::IREETensorExtDialect>();
	}

	void runOnOperation() override {
		fuseInt8SumSteps(getOperation());
		RewritePatternSet stores(&getContext());
		populateReluNormalizationPatterns(stores);
		if (failed(applyPatternsGreedily(getOperation(), std::move(stores))))
			return signalPassFailure();
		RewritePatternSet splits(&getContext());
		splits.add<SplitInexactStorePattern, EndConvDispatchAtStorePattern,
			ReadWindowsInPlacePattern>(&getContext());
		if (failed(applyPatternsGreedily(getOperation(), std::move(splits))))
			return signalPassFailure();

		RewritePatternSet patterns(&getContext());
		// SplitRescaleHeadFromActivationTailPattern is defined but not
		// registered: at post-global-opt, IREE has already broken the
		// 28-op chained body into ~8 small generics. The chain only
		// re-unifies as a single linalg.generic AFTER bufferization. The
		// head-split fold lives in LowerTileToISA.cpp instead, as a fall-
		// back when the simple matmul+rescale match fails.
		patterns.add<FoldInexactTruncFConstant,
			FlattenPointwiseConvToMatmulPattern,
			GatherConvWindowsToMatmulPattern, NameBatchMatmulPattern,
			MergeUnrolledBatchMatmulPattern, SplitBatchMatmulPattern,
			SumToMatmulPattern, FlattenInt8SumPattern,
			TransposeFloatWeightsPattern, GatherInt8AsWordsPattern,
			ConvertDequantMaxPoolQuantPattern, StorePoolChannelsLastPattern,
			FoldF32BiasQDQIntoI32MatmulPattern, SinkExpandPastI32QDQPattern,
			MaterializeBTransposeAsLinalgTransposePattern,
			FuseBroadcastIntoBiasAddPattern,
			FlattenMatmulLike4DToMatmulPattern>(&getContext());
		if (failed(
				applyPatternsGreedily(getOperation(), std::move(patterns)))) {
			return signalPassFailure();
		}
		// The patterns above turn 1x1 convolutions and other ops into matmuls.
		RewritePatternSet matmulSplits(&getContext());
		matmulSplits.add<SplitInexactStorePattern>(&getContext());
		if (failed(
				applyPatternsGreedily(getOperation(), std::move(matmulSplits))))
			return signalPassFailure();
		RewritePatternSet tables(&getContext());
		populateInt8TablePatterns(tables);
		tables.add<FlattenInt8SumPattern>(&getContext());
		if (failed(applyPatternsGreedily(getOperation(), std::move(tables))))
			return signalPassFailure();
		RewritePatternSet pads(&getContext());
		pads.add<PadInt8OnGemminiPattern>(&getContext(), /*benefit=*/2);
		pads.add<PadInt8AsWordsPattern>(&getContext());
		if (failed(applyPatternsGreedily(getOperation(), std::move(pads))))
			signalPassFailure();
	}
};

} // namespace

// createGemminiPreprocessPass() is auto-generated as a friend of
// GemminiPreprocessPassBase by GEN_PASS_DEF_*; do not redeclare here.

} // namespace mlir::iree_compiler::Gemmini
