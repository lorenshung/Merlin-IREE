#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ConvLoop.h"

#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ExactStore.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::iree_compiler::Gemmini {

std::optional<int64_t> getConvLoopStride(linalg::GenericOp conv) {
	SmallVector<AffineMap> maps = conv.getIndexingMapsArray();
	MLIRContext *ctx = conv.getContext();
	AffineExpr h, w, f, y, x, c;
	bindDims(ctx, h, w, f, y, x, c);
	if (maps.size() != 3 || maps[0].getNumResults() != 3 ||
		maps[1] != AffineMap::get(6, 0, {y, x, c, f}, ctx) ||
		maps[2] != AffineMap::get(6, 0, {h, w, f}, ctx))
		return std::nullopt;
	auto kernel = cast<ShapedType>(conv.getDpsInputs()[1].getType());
	if (kernel.isDynamicDim(0) || kernel.getDimSize(0) != kernel.getDimSize(1))
		return std::nullopt;
	int64_t stride = maps[0].compose({1, 0, 0, 0, 0, 0})[0] -
		maps[0].compose({0, 0, 0, 0, 0, 0})[0];
	if (stride < 1 ||
		maps[0] !=
			AffineMap::get(6, 0, {h * stride + y, w * stride + x, c}, ctx))
		return std::nullopt;
	return stride;
}

bool isMulAccBody(linalg::GenericOp op) {
	Block &body = op.getRegion().front();
	auto add = body.getTerminator()->getOperand(0).getDefiningOp<arith::AddIOp>();
	if (!add)
		return false;
	Value other = add.getLhs() == body.getArgument(2) ? add.getRhs()
		: add.getRhs() == body.getArgument(2)		  ? add.getLhs()
													  : Value();
	auto mul = other ? other.getDefiningOp<arith::MulIOp>() : nullptr;
	if (!mul)
		return false;
	auto lhs = mul.getLhs().getDefiningOp<arith::ExtSIOp>();
	auto rhs = mul.getRhs().getDefiningOp<arith::ExtSIOp>();
	return lhs && rhs && lhs.getIn() == body.getArgument(0) &&
		rhs.getIn() == body.getArgument(1);
}

bool isZeroFilled(Value tensor) {
	auto fill = tensor.getDefiningOp<linalg::FillOp>();
	return fill && matchPattern(fill.getInputs()[0], m_Zero());
}

std::optional<WindowedMatmul> matchWindowedMatmul(linalg::GenericOp op) {
	unsigned loops = op.getNumLoops(), first = loops - 6;
	if ((loops != 6 && loops != 7) || op.getNumDpsInputs() != 2 ||
		op.getNumDpsInits() != 1 || op.getNumParallelLoops() != loops - 3 ||
		op.hasDynamicShape() || !isMulAccBody(op))
		return std::nullopt;
	// IREE removes a loop of size 1, and the op's compilation info with it.
	if (llvm::is_contained(op.getStaticLoopRanges(), 1))
		return std::nullopt;
	Value image = op.getDpsInputs()[0], filter = op.getDpsInputs()[1];
	if (!getElementTypeOrSelf(image).isInteger(8) ||
		!getElementTypeOrSelf(filter).isInteger(8) ||
		!getElementTypeOrSelf(op.getDpsInits()[0]).isInteger(32))
		return std::nullopt;
	MLIRContext *ctx = op.getContext();
	auto dim = [&](unsigned i) { return getAffineDimExpr(first + i, ctx); };
	SmallVector<AffineExpr> batch;
	if (first == 1)
		batch.push_back(getAffineDimExpr(0, ctx));
	auto map = [&](ArrayRef<AffineExpr> batch, ArrayRef<AffineExpr> rest) {
		SmallVector<AffineExpr> results(batch);
		llvm::append_range(results, rest);
		return AffineMap::get(loops, 0, results, ctx);
	};
	SmallVector<AffineMap> maps = op.getIndexingMapsArray();
	if (maps[0].getNumResults() != first + 3 ||
		maps[1] != map({}, {dim(3), dim(4), dim(5), dim(2)}) ||
		maps[2] != map(batch, {dim(0), dim(1), dim(2)}))
		return std::nullopt;
	auto step = [&](unsigned loop, unsigned result) {
		SmallVector<int64_t> at(loops, 0);
		int64_t origin = maps[0].compose(at)[first + result];
		at[first + loop] = 1;
		return maps[0].compose(at)[first + result] - origin;
	};
	WindowedMatmul conv{step(0, 0), step(1, 1), step(3, 0)};
	if (conv.strideH < 1 || conv.strideW < 1 || conv.dilationH < 1 ||
		maps[0] !=
			map(batch,
				{dim(0) * conv.strideH + dim(3) * conv.dilationH,
					dim(1) * conv.strideW + dim(4), dim(5)}))
		return std::nullopt;
	return conv;
}

bool isPerChannelBias(AffineMap map) {
	return map.getNumResults() == 1 &&
		map.getResult(0) ==
			getAffineDimExpr(map.getNumDims() - 1, map.getContext());
}

bool isPacked(MemRefType type) {
	SmallVector<int64_t> strides;
	int64_t offset;
	if (!type.hasStaticShape() ||
		failed(type.getStridesAndOffset(strides, offset)))
		return false;
	int64_t expected = 1;
	for (int64_t i = type.getRank() - 1; i >= 0; --i) {
		if (type.getDimSize(i) != 1 && strides[i] != expected)
			return false;
		expected *= type.getDimSize(i);
	}
	return true;
}

FailureOr<int64_t> getOutputRowPitchInPixels(MemRefType type) {
	SmallVector<int64_t> strides;
	int64_t offset, rank = type.getRank();
	if (rank < 3 || rank > 4 || (rank == 4 && type.getDimSize(0) != 1) ||
		failed(type.getStridesAndOffset(strides, offset)))
		return failure();
	int64_t row = strides[rank - 3], pixel = strides[rank - 2];
	if (strides[rank - 1] != 1 || pixel != type.getDimSize(rank - 1) ||
		ShapedType::isDynamic(row) || row % pixel != 0)
		return failure();
	return row / pixel;
}

static std::optional<double> getFloatConstant(Value value) {
	if (auto trunc = value.getDefiningOp<arith::TruncFOp>())
		value = trunc.getIn();
	FloatAttr attr;
	if (!matchPattern(value, m_Constant(&attr)))
		return std::nullopt;
	return attr.getValueAsDouble();
}

Value getElementwiseUse(Value tensor) {
	while (tensor.hasOneUse()) {
		OpOperand &use = *tensor.use_begin();
		if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(use.getOwner())) {
			tensor = use.getOwner()->getResult(0);
			continue;
		}
		auto generic = dyn_cast<linalg::GenericOp>(use.getOwner());
		if (!generic || generic.getNumResults() != 1 ||
			generic.getNumParallelLoops() != generic.getNumLoops() ||
			!generic.isDpsInput(&use))
			return nullptr;
		return generic.getMatchingBlockArgument(&use);
	}
	return nullptr;
}

static Value followIntoConsumer(Value scalar) {
	if (!scalar.hasOneUse())
		return scalar;
	auto yield = dyn_cast<linalg::YieldOp>(*scalar.user_begin());
	if (!yield || yield->getParentOp()->getNumResults() != 1)
		return scalar;
	Value next = getElementwiseUse(yield->getParentOp()->getResult(0));
	return next ? next : scalar;
}

template <typename OpTy> static Operation *getOnlyUser(Value scalar) {
	scalar = followIntoConsumer(scalar);
	if (!scalar.hasOneUse())
		return nullptr;
	Operation *user = *scalar.user_begin();
	return isa<OpTy>(user) && user->getOperand(0) == scalar ? user : nullptr;
}

std::optional<Int8Requant> matchAnyInt8Requant(Value value) {
	Int8Requant requant;
	auto step = [&]<typename OpTy>(std::optional<double> *constant = nullptr) {
		Operation *op = getOnlyUser<OpTy>(value);
		if (!op)
			return false;
		if (constant && !(*constant = getFloatConstant(op->getOperand(1))))
			return false;
		requant.ops.push_back(op);
		value = op->getResult(0);
		return true;
	};
	std::optional<double> scaleIn, scaleOut, zeroPoint, low, high;
	if (!step.operator()<arith::SIToFPOp>() ||
		!step.operator()<arith::MulFOp>(&scaleIn))
		return std::nullopt;
	if (!step.operator()<arith::DivFOp>(&scaleOut))
		scaleOut = 1.0;
	if (!step.operator()<math::RoundEvenOp>() ||
		!step.operator()<arith::AddFOp>(&zeroPoint) ||
		!step.operator()<arith::MaximumFOp>(&low) ||
		!step.operator()<arith::MinimumFOp>(&high) ||
		!step.operator()<arith::FPToSIOp>())
		return std::nullopt;
	if (*scaleOut == 0.0 || !value.getType().isInteger(8))
		return std::nullopt;
	requant.mul = cast<arith::MulFOp>(requant.ops[1]);
	requant.div = dyn_cast<arith::DivFOp>(requant.ops[2]);
	requant.min = cast<arith::MinimumFOp>(requant.ops.end()[-2]);
	requant.max = cast<arith::MaximumFOp>(requant.ops.end()[-3]);
	requant.add = cast<arith::AddFOp>(requant.ops.end()[-4]);
	requant.scaleIn = *scaleIn;
	requant.scaleOut = *scaleOut;
	requant.zeroPoint = *zeroPoint;
	requant.low = *low;
	requant.high = *high;
	return requant;
}

std::optional<Int8Requant> matchInt8Requant(Value value) {
	std::optional<Int8Requant> requant = matchAnyInt8Requant(value);
	if (!requant || requant->zeroPoint != 0.0 || requant->low != -128.0 ||
		requant->high != 127.0 || !requant->mul.getType().isF32())
		return std::nullopt;
	std::optional<float> scale =
		fitStoreScale(requant->scaleIn, requant->scaleOut);
	if (!scale)
		return std::nullopt;
	requant->storeScale = *scale;
	return requant;
}

Value getIdentityRequantSource(arith::FPToSIOp quant) {
	auto minF = quant.getIn().getDefiningOp<arith::MinimumFOp>();
	auto maxF =
		minF ? minF.getLhs().getDefiningOp<arith::MaximumFOp>() : nullptr;
	auto add = maxF ? maxF.getLhs().getDefiningOp<arith::AddFOp>() : nullptr;
	auto round = add ? add.getLhs().getDefiningOp<math::RoundEvenOp>() : nullptr;
	auto cast =
		round ? round.getOperand().getDefiningOp<arith::SIToFPOp>() : nullptr;
	if (!cast || !cast.getIn().getType().isInteger(8) ||
		!quant.getType().isInteger(8) ||
		getFloatConstant(minF.getRhs()) != 127.0 ||
		getFloatConstant(maxF.getRhs()) != -128.0 ||
		getFloatConstant(add.getRhs()) != 0.0)
		return nullptr;
	return cast.getIn();
}

Value matchReluSource(Value value) {
	auto select = value.getDefiningOp<arith::SelectOp>();
	auto compare = select ? select.getCondition().getDefiningOp<arith::CmpIOp>()
						  : nullptr;
	if (!compare || compare.getPredicate() != arith::CmpIPredicate::sgt ||
		compare.getLhs() != select.getTrueValue() ||
		!matchPattern(compare.getRhs(), m_Zero()) ||
		!matchPattern(select.getFalseValue(), m_Zero()))
		return nullptr;
	return select.getTrueValue();
}

static Value getRelu(Value source) {
	for (Operation *user : source.getUsers())
		if (isa<arith::SelectOp>(user) &&
			matchReluSource(user->getResult(0)) == source &&
			source.hasNUses(2))
			return user->getResult(0);
	return nullptr;
}

static Value getIdentityRequant(Value source) {
	std::optional<Int8Requant> requant = matchInt8Requant(source);
	if (requant && requant->scaleIn == requant->scaleOut)
		return requant->getResult();
	Value value = source;
	for (int i = 0; i < 6; ++i) {
		if (!value.hasOneUse() || (*value.user_begin())->getNumResults() != 1)
			return nullptr;
		value = (*value.user_begin())->getResult(0);
	}
	auto quant = value.getDefiningOp<arith::FPToSIOp>();
	return quant && getIdentityRequantSource(quant) == source ? value : nullptr;
}

// IREE moves a dequantization into the dispatch that reads it, unless that
// reader is elementwise and joins this dispatch instead.
static bool isDequantizedElsewhere(Value stored) {
	if (!isa<BlockArgument>(stored) || !stored.hasOneUse() ||
		!isa<arith::SIToFPOp>(*stored.user_begin()))
		return false;
	Value result = stored.getParentBlock()->getParentOp()->getResult(0);
	return getElementTypeOrSelf(result).isF32() && !getElementwiseUse(result);
}

bool endsConvDispatch(Value stored) {
	bool isLast =
		stored.hasOneUse() && isa<linalg::YieldOp>(*stored.user_begin());
	return isLast || isDequantizedElsewhere(stored);
}

std::optional<ConvStore> matchConvStore(Value biased) {
	std::optional<Int8Requant> requant = matchInt8Requant(biased);
	if (!requant)
		return std::nullopt;
	bool relu = false;
	Value stored = followIntoConsumer(requant->getResult());
	while (true) {
		Value next = getIdentityRequant(stored);
		if (!next && !relu && (next = getRelu(stored)))
			relu = true;
		if (!next)
			break;
		stored = followIntoConsumer(next);
	}
	return ConvStore{requant->storeScale, relu, stored};
}

static bool isElementwise(Operation *op) {
	auto generic = dyn_cast<linalg::GenericOp>(op);
	return generic && generic.hasPureTensorSemantics() &&
		generic.getNumResults() == 1 &&
		generic.getNumParallelLoops() == generic.getNumLoops();
}

static bool isZero(Value value) {
	return matchPattern(value, m_Zero()) || matchPattern(value, m_AnyZeroFloat());
}

/// Returns x when `value` is max(x, 0) in any integer or float spelling. The
/// float forms agree only when x is never NaN.
static Value matchAnyReluSource(Value value) {
	Operation *op = value.getDefiningOp();
	if (isa_and_nonnull<arith::MaxSIOp, arith::MaximumFOp, arith::MaxNumFOp>(op))
		return isZero(op->getOperand(1)) ? op->getOperand(0) : nullptr;
	auto select = dyn_cast_or_null<arith::SelectOp>(op);
	Operation *compare =
		select ? select.getCondition().getDefiningOp() : nullptr;
	if (!compare || compare->getNumOperands() != 2 ||
		!isZero(compare->getOperand(1)))
		return nullptr;
	bool keepsPositive, keepsNegative;
	if (auto cmp = dyn_cast<arith::CmpIOp>(compare)) {
		using P = arith::CmpIPredicate;
		keepsPositive =
			llvm::is_contained({P::sgt, P::sge}, cmp.getPredicate());
		keepsNegative =
			llvm::is_contained({P::slt, P::sle}, cmp.getPredicate());
	} else if (auto cmp = dyn_cast<arith::CmpFOp>(compare)) {
		using P = arith::CmpFPredicate;
		keepsPositive = llvm::is_contained(
			{P::OGT, P::OGE, P::UGT, P::UGE}, cmp.getPredicate());
		keepsNegative = llvm::is_contained(
			{P::OLT, P::OLE, P::ULT, P::ULE}, cmp.getPredicate());
	} else {
		return nullptr;
	}
	Value kept = keepsPositive ? select.getTrueValue() : select.getFalseValue();
	Value dropped =
		keepsPositive ? select.getFalseValue() : select.getTrueValue();
	return (keepsPositive || keepsNegative) && isZero(dropped) &&
			kept == compare->getOperand(0)
		? kept
		: nullptr;
}

static Value createRelu(OpBuilder &b, Location loc, Value source) {
	Value zero = b.create<arith::ConstantOp>(
		loc, b.getIntegerAttr(source.getType(), 0));
	Value positive = b.create<arith::CmpIOp>(
		loc, arith::CmpIPredicate::sgt, source, zero);
	return b.create<arith::SelectOp>(loc, positive, source, zero);
}

/// Replaces `source` with its ReLU in every op that already reads it.
static void insertReluAfter(Value source, PatternRewriter &rewriter) {
	OpBuilder::InsertionGuard guard(rewriter);
	rewriter.setInsertionPointAfterValue(source);
	auto isOldUse = [&, users = SmallPtrSet<Operation *, 4>(
						source.user_begin(), source.user_end())](OpOperand &use) {
		return users.contains(use.getOwner());
	};
	Value relu = createRelu(rewriter, source.getLoc(), source);
	rewriter.replaceUsesWithIf(source, relu, isOldUse);
}

/// Whether only the ReLU `relu` reads its source.
static bool isOnlyReadByRelu(Value source, Value relu) {
	auto select = relu.getDefiningOp<arith::SelectOp>();
	Operation *compare =
		select ? select.getCondition().getDefiningOp() : nullptr;
	return llvm::all_of(source.getUsers(), [&](Operation *user) {
		return user == relu.getDefiningOp() || user == compare;
	});
}

/// Follows a block argument back to the scalar that the elementwise generic
/// before it yields, when nothing else reads that generic.
static Value followIntoProducer(Value scalar) {
	auto arg = dyn_cast<BlockArgument>(scalar);
	if (!arg)
		return scalar;
	auto generic = cast<linalg::GenericOp>(arg.getOwner()->getParentOp());
	if (arg.getArgNumber() >= generic.getNumDpsInputs())
		return scalar;
	OpOperand *operand = generic.getDpsInputOperand(arg.getArgNumber());
	auto producer = operand->get().getDefiningOp<linalg::GenericOp>();
	if (!producer || !isElementwise(producer) || !operand->get().hasOneUse())
		return scalar;
	return producer.getBody()->getTerminator()->getOperand(0);
}

// max(i8, 0), however it is written.
struct NormalizeInt8ReluPattern final : RewritePattern {
	NormalizeInt8ReluPattern(MLIRContext *ctx)
		: RewritePattern(MatchAnyOpTypeTag(), 1, ctx) {}

	LogicalResult matchAndRewrite(
		Operation *op, PatternRewriter &rewriter) const override {
		if (!isa<arith::MaxSIOp, arith::SelectOp>(op) ||
			!isElementwise(op->getParentOp()) ||
			!op->getResult(0).getType().isInteger(8) ||
			matchReluSource(op->getResult(0)))
			return failure();
		Value source = matchAnyReluSource(op->getResult(0));
		if (!source)
			return failure();
		rewriter.replaceOp(op, createRelu(rewriter, op->getLoc(), source));
		return success();
	}
};

// clip(rounded, 0, high) is min(relu(clip(rounded, -128, 127)), high).
struct SplitReluFromClipPattern final : OpRewritePattern<arith::FPToSIOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		arith::FPToSIOp quant, PatternRewriter &rewriter) const override {
		auto high = quant.getIn().getDefiningOp<arith::MinimumFOp>();
		auto low =
			high ? high.getLhs().getDefiningOp<arith::MaximumFOp>() : nullptr;
		if (!low || !isElementwise(quant->getParentOp()) ||
			!quant.getType().isInteger(8) || !high->hasOneUse() ||
			!low->hasOneUse() || getFloatConstant(low.getRhs()) != 0.0)
			return failure();
		auto add = low.getLhs().getDefiningOp<arith::AddFOp>();
		std::optional<double> limit = getFloatConstant(high.getRhs());
		if (!add || !add.getLhs().getDefiningOp<math::RoundEvenOp>() ||
			getFloatConstant(add.getRhs()) != 0.0 || !limit || *limit < 0 ||
			*limit > 127 || *limit != std::floor(*limit))
			return failure();

		Location loc = quant.getLoc();
		auto constant = [&](double value) -> Value {
			return rewriter.create<arith::ConstantOp>(
				loc, rewriter.getFloatAttr(low.getType(), value));
		};
		rewriter.setInsertionPoint(quant);
		Value wide = rewriter.create<arith::MaximumFOp>(
			loc, low.getLhs(), constant(-128.0));
		wide = rewriter.create<arith::MinimumFOp>(loc, wide, constant(127.0));
		Value result = createRelu(rewriter, loc,
			rewriter.create<arith::FPToSIOp>(loc, quant.getType(), wide));
		if (*limit < 127)
			result = rewriter.create<arith::MinSIOp>(loc, result,
				rewriter.create<arith::ConstantOp>(
					loc, rewriter.getI8IntegerAttr((int8_t)*limit)));
		rewriter.replaceOp(quant, result);
		return success();
	}
};

// A positive scale commutes with ReLU, so requant(relu(i32)) is
// relu(requant(i32)).
struct SinkReluPastRequantPattern final : OpRewritePattern<arith::SIToFPOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		arith::SIToFPOp cast, PatternRewriter &rewriter) const override {
		Value relu = cast.getIn();
		Value source = matchAnyReluSource(relu);
		if (!source || !relu.getType().isInteger(32) || !relu.hasOneUse() ||
			!isElementwise(cast->getParentOp()))
			return failure();
		std::optional<Int8Requant> requant = matchInt8Requant(relu);
		if (!requant || requant->scaleIn <= 0 || requant->scaleOut <= 0)
			return failure();
		insertReluAfter(requant->getResult(), rewriter);
		rewriter.modifyOpInPlace(
			cast, [&] { cast.getInMutable().assign(source); });
		return success();
	}
};

// relu(f32(i8) * scale) is f32(relu(i8)) * scale when the scale is positive.
struct HoistReluAboveDequantPattern final : RewritePattern {
	HoistReluAboveDequantPattern(MLIRContext *ctx)
		: RewritePattern(MatchAnyOpTypeTag(), 1, ctx) {}

	LogicalResult matchAndRewrite(
		Operation *op, PatternRewriter &rewriter) const override {
		if (!isa<arith::MaximumFOp, arith::MaxNumFOp, arith::SelectOp>(op) ||
			!isElementwise(op->getParentOp()) ||
			!op->getResult(0).getType().isF32())
			return failure();
		Value relu = op->getResult(0), source = matchAnyReluSource(relu);
		if (!source || !isOnlyReadByRelu(source, relu))
			return failure();
		auto scaled = followIntoProducer(source).getDefiningOp<arith::MulFOp>();
		std::optional<double> scale =
			scaled ? getFloatConstant(scaled.getRhs()) : std::nullopt;
		if (!scale || *scale <= 0)
			return failure();
		auto dequant =
			followIntoProducer(scaled.getLhs()).getDefiningOp<arith::SIToFPOp>();
		if (!dequant || !dequant.getIn().getType().isInteger(8) ||
			!dequant->hasOneUse() ||
			(source != scaled.getResult() && !scaled->hasOneUse()))
			return failure();

		{
			OpBuilder::InsertionGuard guard(rewriter);
			rewriter.setInsertionPoint(dequant);
			Value positive =
				createRelu(rewriter, dequant.getLoc(), dequant.getIn());
			rewriter.modifyOpInPlace(
				dequant, [&] { dequant.getInMutable().assign(positive); });
		}
		auto generic = cast<linalg::GenericOp>(op->getParentOp());
		auto arg = dyn_cast<BlockArgument>(source);
		bool isOnlyRelu = arg && relu.hasOneUse() &&
			isa<linalg::YieldOp>(*relu.user_begin());
		OpOperand *input =
			isOnlyRelu ? generic.getDpsInputOperand(arg.getArgNumber()) : nullptr;
		if (input && input->get().getType() == generic.getResult(0).getType() &&
			generic.getMatchingIndexingMap(input) ==
				generic.getMatchingIndexingMap(generic.getDpsInitOperand(0)))
			rewriter.replaceOp(generic, input->get());
		else
			rewriter.replaceOp(op, source);
		return success();
	}
};

void populateReluNormalizationPatterns(RewritePatternSet &patterns) {
	patterns.add<NormalizeInt8ReluPattern, SplitReluFromClipPattern,
		SinkReluPastRequantPattern, HoistReluAboveDequantPattern>(
		patterns.getContext());
}

FailureOr<Value> splitAfter(Value scalar, RewriterBase &rewriter) {
	if (auto arg = dyn_cast<BlockArgument>(scalar)) {
		auto reader = cast<linalg::GenericOp>(arg.getOwner()->getParentOp());
		return reader.getDpsInputOperand(arg.getArgNumber())->get();
	}
	auto generic = cast<linalg::GenericOp>(scalar.getDefiningOp()->getParentOp());
	OpOperand *init = generic.getDpsInitOperand(0);
	Operation *yield = generic.getBody()->getTerminator();
	if (yield->getOperand(0) == scalar)
		return generic.getResult(0);
	if (!isElementwise(generic) || !generic.getMatchingIndexingMap(init).isIdentity() ||
		!generic.getMatchingBlockArgument(init).use_empty())
		return failure();

	SetVector<Operation *> rest;
	SetVector<Value> inputs;
	SmallVector<Value> pending(yield->getOperands());
	while (!pending.empty()) {
		Value value = pending.pop_back_val();
		if (value == scalar)
			continue;
		if (auto arg = dyn_cast<BlockArgument>(value))
			inputs.insert(arg);
		else if (value.getParentBlock() == generic.getBody() &&
			rest.insert(value.getDefiningOp()))
			llvm::append_range(pending, value.getDefiningOp()->getOperands());
	}

	OpBuilder::InsertionGuard guard(rewriter);
	rewriter.setInsertionPoint(generic);
	Location loc = generic.getLoc();
	auto type = cast<RankedTensorType>(generic.getResult(0).getType());
	Value empty = rewriter.create<tensor::EmptyOp>(loc,
		tensor::getMixedSizes(rewriter, loc, init->get()), scalar.getType());
	auto head = rewriter.create<linalg::GenericOp>(loc, empty.getType(),
		generic.getDpsInputs(), empty, generic.getIndexingMapsArray(),
		generic.getIteratorTypesArray(),
		[&](OpBuilder &b, Location l, ValueRange args) {
			IRMapping map;
			map.map(generic.getBody()->getArguments(), args);
			for (Operation &op : generic.getBody()->without_terminator())
				b.clone(op, map);
			b.create<linalg::YieldOp>(l, map.lookup(scalar));
		});

	SmallVector<Value> operands = {head.getResult(0)};
	SmallVector<AffineMap> maps = {
		rewriter.getMultiDimIdentityMap(generic.getNumLoops())};
	for (Value input : inputs) {
		OpOperand *operand = generic.getDpsInputOperand(
			cast<BlockArgument>(input).getArgNumber());
		operands.push_back(operand->get());
		maps.push_back(generic.getMatchingIndexingMap(operand));
	}
	maps.push_back(maps.front());
	rewriter.replaceOpWithNewOp<linalg::GenericOp>(generic, type, operands,
		init->get(), maps, generic.getIteratorTypesArray(),
		[&](OpBuilder &b, Location l, ValueRange args) {
			IRMapping map;
			map.map(scalar, args[0]);
			for (auto [i, input] : llvm::enumerate(inputs))
				map.map(input, args[i + 1]);
			for (Operation &op : generic.getBody()->without_terminator())
				if (rest.contains(&op))
					b.clone(op, map);
			b.create<linalg::YieldOp>(l, map.lookup(yield->getOperand(0)));
		});
	return head.getResult(0);
}

} // namespace mlir::iree_compiler::Gemmini
