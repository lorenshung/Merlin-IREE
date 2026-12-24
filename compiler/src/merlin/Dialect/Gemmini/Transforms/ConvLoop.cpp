#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ConvLoop.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"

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

std::optional<Int8Requant> matchInt8Requant(Value value) {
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
		!step.operator()<arith::MulFOp>(&scaleIn) ||
		!step.operator()<arith::DivFOp>(&scaleOut) ||
		!step.operator()<math::RoundEvenOp>() ||
		!step.operator()<arith::AddFOp>(&zeroPoint) ||
		!step.operator()<arith::MaximumFOp>(&low) ||
		!step.operator()<arith::MinimumFOp>(&high) ||
		!step.operator()<arith::FPToSIOp>())
		return std::nullopt;
	if (*scaleOut == 0.0 || *zeroPoint != 0.0 || *low != -128.0 ||
		*high != 127.0 || !value.getType().isInteger(8))
		return std::nullopt;
	requant.scaleIn = *scaleIn;
	requant.scaleOut = *scaleOut;
	return requant;
}

bool isIdentityRequant(arith::FPToSIOp quant, Value source) {
	auto isConstant = [](Value value, double expected) {
		FloatAttr attr;
		return matchPattern(value, m_Constant(&attr)) &&
			attr.getValueAsDouble() == expected;
	};
	auto minF = quant.getIn().getDefiningOp<arith::MinimumFOp>();
	if (!minF || !isConstant(minF.getRhs(), 127.0))
		return false;
	auto maxF = minF.getLhs().getDefiningOp<arith::MaximumFOp>();
	if (!maxF || !isConstant(maxF.getRhs(), -128.0))
		return false;
	auto add = maxF.getLhs().getDefiningOp<arith::AddFOp>();
	if (!add || !isConstant(add.getRhs(), 0.0))
		return false;
	auto round = add.getLhs().getDefiningOp<math::RoundEvenOp>();
	if (!round)
		return false;
	auto cast = round.getOperand().getDefiningOp<arith::SIToFPOp>();
	return cast && cast.getIn() == source && source.getType().isInteger(8) &&
		quant.getType().isInteger(8);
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
	return quant && isIdentityRequant(quant, source) ? value : nullptr;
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
	bool isLast =
		stored.hasOneUse() && isa<linalg::YieldOp>(*stored.user_begin());
	if (!isLast && !isDequantizedElsewhere(stored))
		return std::nullopt;
	return ConvStore{requant->scaleIn, requant->scaleOut, relu, stored};
}

} // namespace mlir::iree_compiler::Gemmini
