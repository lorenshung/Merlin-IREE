#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Int8Table.h"

#include <cmath>

#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ConvLoop.h"
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Passes.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"

namespace mlir::iree_compiler::Gemmini {

static bool computesEachElement(linalg::GenericOp generic) {
	return generic.hasPureTensorSemantics() && generic.getNumResults() == 1 &&
		generic.getNumParallelLoops() == generic.getNumLoops() &&
		generic.getIndexingMapsArray().back().isIdentity();
}

static bool isElementwiseOnTensors(linalg::GenericOp generic) {
	return computesEachElement(generic) &&
		llvm::all_of(generic.getIndexingMapsArray(),
			[](AffineMap map) { return map.isIdentity(); });
}

/// The scalar that the elementwise generic before `arg` yields into it, when
/// nothing else reads that generic. Null if there is none.
static Value getProducedScalar(BlockArgument arg) {
	auto reader = dyn_cast<linalg::GenericOp>(arg.getOwner()->getParentOp());
	if (!reader || !reader.hasPureTensorSemantics() ||
		reader.getNumParallelLoops() != reader.getNumLoops() ||
		arg.getArgNumber() >= reader.getNumDpsInputs())
		return nullptr;
	Value tensor = reader.getDpsInputs()[arg.getArgNumber()];
	auto producer = tensor.getDefiningOp<linalg::GenericOp>();
	return producer && tensor.hasOneUse() && computesEachElement(producer)
		? producer.getBody()->getTerminator()->getOperand(0)
		: nullptr;
}

static bool collect(Value value, bool throughProducers, Int8Function &function) {
	if (matchPattern(value, m_Constant()))
		return true;
	Int8Function inner = function;
	bool reachesInputs = false;
	if (Operation *op = value.getDefiningOp()) {
		inner.ops.insert(op);
		reachesInputs = llvm::all_of(op->getOperands(),
			[&](Value v) { return collect(v, throughProducers, inner); });
	} else if (throughProducers) {
		Value produced = getProducedScalar(cast<BlockArgument>(value));
		reachesInputs = produced && collect(produced, throughProducers, inner);
	}
	if (reachesInputs) {
		function = std::move(inner);
		return true;
	}
	if (!value.getType().isSignlessInteger(8))
		return false;
	function.inputs.insert(value);
	return true;
}

std::optional<Int8Function> matchInt8Function(
	Value result, bool throughProducers) {
	Int8Function function{result, {}, {}};
	if (!result.getType().isSignlessInteger(8) ||
		!collect(result, throughProducers, function) ||
		function.inputs.empty() || function.inputs.contains(result))
		return std::nullopt;
	return function;
}

static bool compare(arith::CmpIPredicate predicate, float a, float b) {
	switch (predicate) {
	case arith::CmpIPredicate::eq:
		return a == b;
	case arith::CmpIPredicate::ne:
		return a != b;
	case arith::CmpIPredicate::slt:
		return a < b;
	case arith::CmpIPredicate::sle:
		return a <= b;
	case arith::CmpIPredicate::sgt:
		return a > b;
	default:
		return a >= b;
	}
}

/// Computes one f32 or integer op. Integers are held as signed values in f32,
/// which is exact up to 2^24.
static std::optional<float> evaluateOp(Operation *op, ArrayRef<float> in) {
	// A negative integer is larger than every other one when read as unsigned.
	auto isBelowUnsigned = [](float a, float b) {
		return (a < 0) == (b < 0) ? a < b : b < 0;
	};
	return TypeSwitch<Operation *, std::optional<float>>(op)
		.Case<arith::SIToFPOp, arith::ExtSIOp, arith::TruncIOp>(
			[&](auto) { return in[0]; })
		.Case<arith::FPToSIOp>([&](auto) { return std::trunc(in[0]); })
		.Case<arith::MulFOp, arith::MulIOp>(
			[&](auto) { return in[0] * in[1]; })
		.Case<arith::DivFOp>([&](auto) { return in[0] / in[1]; })
		.Case<arith::AddFOp, arith::AddIOp>(
			[&](auto) { return in[0] + in[1]; })
		.Case<arith::SubFOp, arith::SubIOp>(
			[&](auto) { return in[0] - in[1]; })
		.Case<arith::MaximumFOp, arith::MaxNumFOp, arith::MaxSIOp>(
			[&](auto) { return std::max(in[0], in[1]); })
		.Case<arith::MinimumFOp, arith::MinNumFOp, arith::MinSIOp>(
			[&](auto) { return std::min(in[0], in[1]); })
		.Case<arith::MinUIOp>(
			[&](auto) { return isBelowUnsigned(in[0], in[1]) ? in[0] : in[1]; })
		.Case<arith::MaxUIOp>(
			[&](auto) { return isBelowUnsigned(in[0], in[1]) ? in[1] : in[0]; })
		.Case<math::RoundEvenOp>([&](auto) { return std::nearbyintf(in[0]); })
		.Case<arith::ShRSIOp>([&](auto) -> std::optional<float> {
			if (in[1] < 0 || in[1] > 7)
				return std::nullopt;
			return std::floor(std::ldexp(in[0], -(int)in[1]));
		})
		.Case<arith::CmpIOp>([&](auto cmp) -> std::optional<float> {
			if (cmp.getPredicate() >= arith::CmpIPredicate::ult)
				return std::nullopt;
			return compare(cmp.getPredicate(), in[0], in[1]);
		})
		.Case<arith::CmpFOp>([&](auto cmp) -> std::optional<float> {
			// Inputs are never NaN, so ordered and unordered agree.
			using P = arith::CmpFPredicate;
			switch (cmp.getPredicate()) {
			case P::OGT:
			case P::UGT:
				return in[0] > in[1];
			case P::OGE:
			case P::UGE:
				return in[0] >= in[1];
			case P::OLT:
			case P::ULT:
				return in[0] < in[1];
			case P::OLE:
			case P::ULE:
				return in[0] <= in[1];
			default:
				return std::nullopt;
			}
		})
		.Case<arith::SelectOp>(
			[&](auto) { return in[0] != 0.0f ? in[1] : in[2]; })
		.Default([](Operation *) { return std::nullopt; });
}

/// Whether a scalar of `type` holds `value` exactly.
static bool isRepresentable(float value, Type type) {
	if (type.isF32())
		return std::isfinite(value);
	if (type.isInteger(1))
		return value == 0.0f || value == 1.0f;
	if (!type.isSignlessInteger() || type.getIntOrFloatBitWidth() < 8)
		return false;
	float limit = std::ldexp(1.0f, std::min(24u, type.getIntOrFloatBitWidth() - 1));
	return value >= -limit && value < limit;
}

static std::optional<float> evaluate(
	Value value, llvm::SmallDenseMap<Value, float> &known) {
	if (auto it = known.find(value); it != known.end())
		return it->second;
	Attribute constant;
	std::optional<float> result;
	if (matchPattern(value, m_Constant(&constant))) {
		if (auto f = dyn_cast<FloatAttr>(constant); f && f.getType().isF32())
			result = f.getValue().convertToFloat();
		else if (auto i = dyn_cast<IntegerAttr>(constant))
			result = static_cast<float>(i.getValue().getSExtValue());
	} else if (auto arg = dyn_cast<BlockArgument>(value)) {
		result = evaluate(getProducedScalar(arg), known);
	} else {
		SmallVector<float, 3> in;
		for (Value operand : value.getDefiningOp()->getOperands()) {
			std::optional<float> v = evaluate(operand, known);
			if (!v)
				return std::nullopt;
			in.push_back(*v);
		}
		result = evaluateOp(value.getDefiningOp(), in);
	}
	if (!result || !isRepresentable(*result, value.getType()))
		return std::nullopt;
	known[value] = *result;
	return result;
}

FailureOr<SmallVector<int8_t>> Int8Function::tabulate() const {
	SmallVector<int8_t> table(1 << (8 * inputs.size()));
	for (int64_t i = 0, e = table.size(); i < e; ++i) {
		llvm::SmallDenseMap<Value, float> known;
		for (auto [j, input] : llvm::enumerate(llvm::reverse(inputs)))
			known[input] = static_cast<int8_t>(i >> (8 * j));
		std::optional<float> value = evaluate(result, known);
		if (!value)
			return failure();
		table[i] = static_cast<int8_t>(*value);
	}
	return table;
}

Value createInt8Table(OpBuilder &b, Location loc, ArrayRef<int8_t> entries) {
	auto type = RankedTensorType::get({256}, b.getI8Type());
	return b.create<arith::ConstantOp>(
		loc, DenseElementsAttr::get(type, entries));
}

Value lookUpInt8(OpBuilder &b, Location loc, Value table, Value x) {
	Value index = b.create<arith::IndexCastUIOp>(loc, b.getIndexType(), x);
	return b.create<tensor::ExtractOp>(loc, table, index);
}

static std::optional<float> evaluateAt(
	Value value, const Int8Function &function, int x, int y) {
	llvm::SmallDenseMap<Value, float> known;
	known[function.inputs[0]] = x;
	known[function.inputs[1]] = y;
	return evaluate(value, known);
}

/// The sum of both inputs before anything rounds it. Null if there is none.
static Value getUnroundedSum(const Int8Function &function) {
	if (function.inputs.size() != 2)
		return nullptr;
	// ops lists each op before its operands, so this starts at the inputs.
	for (Operation *op : llvm::reverse(function.ops)) {
		if (!isa<math::RoundEvenOp>(op))
			continue;
		Value sum = op->getOperand(0);
		std::optional<float> zero = evaluateAt(sum, function, 0, 0);
		std::optional<float> x = evaluateAt(sum, function, 64, 0);
		std::optional<float> y = evaluateAt(sum, function, 0, 64);
		if (zero && x && y && *x != *zero && *y != *zero)
			return sum;
	}
	return nullptr;
}

std::optional<ShiftedSum> fitShiftedSum(
	const Int8Function &function, ArrayRef<int8_t> table) {
	Value unrounded = getUnroundedSum(function);
	if (!unrounded)
		return std::nullopt;
	SmallVector<double> first, second;
	double largest = 1;
	for (int i = 0; i < 256; ++i) {
		std::optional<float> x =
			evaluateAt(unrounded, function, static_cast<int8_t>(i), 0);
		std::optional<float> y =
			evaluateAt(unrounded, function, 0, static_cast<int8_t>(i));
		if (!x || !y)
			return std::nullopt;
		first.push_back(*x);
		second.push_back(*y - first[0]);
		largest = std::max({largest, std::abs(first[i]), std::abs(second[i])});
	}

	auto [low, high] = std::minmax_element(table.begin(), table.end());
	ShiftedSum sum{{}, {}, 28 - std::ilogb(largest), *low, *high};
	if (sum.shift < 1)
		return std::nullopt;
	double one = std::ldexp(1.0, sum.shift);
	for (int i = 0; i < 256; ++i) {
		sum.first.push_back(std::llround(first[i] * one));
		sum.second.push_back(std::llround((second[i] + 0.5) * one));
	}
	auto shifted = [&](int64_t i) {
		return (sum.first[i >> 8] + sum.second[i & 255]) >> sum.shift;
	};
	// Whatever follows the rounding may add a zero point.
	auto inside = llvm::find_if(
		table, [&](int8_t v) { return v > sum.low && v < sum.high; });
	if (inside == table.end())
		return std::nullopt;
	int64_t zeroPoint = *inside - shifted(inside - table.begin());
	if (std::abs(zeroPoint) > 128)
		return std::nullopt;
	for (int32_t &entry : sum.second)
		entry += zeroPoint << sum.shift;
	for (auto [i, wanted] : llvm::enumerate(table))
		if (std::clamp<int64_t>(shifted(i), sum.low, sum.high) != wanted)
			return std::nullopt;
	return sum;
}

Value createShiftedSum(OpBuilder &b, Location loc, const ShiftedSum &sum,
	Value first, Value second) {
	auto constant = [&](int64_t value) -> Value {
		return b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(value));
	};
	Value v = b.create<arith::AddIOp>(loc, first, second);
	v = b.create<arith::ShRSIOp>(loc, v, constant(sum.shift));
	v = b.create<arith::MaxSIOp>(loc, v, constant(sum.low));
	v = b.create<arith::MinSIOp>(loc, v, constant(sum.high));
	return b.create<arith::TruncIOp>(loc, b.getI8Type(), v);
}

static float roundAndClip(float value) {
	return std::fmin(std::fmax(std::nearbyintf(value), -128.0f), 127.0f);
}

std::optional<ScaledSum> fitRoundedSum(
	const Int8Function &function, ArrayRef<int8_t> table) {
	Value unrounded = getUnroundedSum(function);
	if (!unrounded)
		return std::nullopt;
	ScaledSum sum{*evaluateAt(unrounded, function, 64, 0) / 64,
		*evaluateAt(unrounded, function, 0, 64) / 64,
		*llvm::min_element(table) >= 0};
	// matchInt8Sum splits the scales between load and store like this.
	double largest = std::max(
		{1.0, std::abs((double)sum.first), std::abs((double)sum.second)});
	float first = sum.first / largest, second = sum.second / largest;
	for (auto [i, wanted] : llvm::enumerate(table)) {
		float v = roundAndClip(static_cast<int8_t>(i >> 8) * first) +
			roundAndClip(static_cast<int8_t>(i) * second);
		v = roundAndClip(v * static_cast<float>(largest));
		if (sum.relu)
			v = std::fmax(v, 0.0f);
		if (std::abs(v - wanted) > kMaxRoundedSumError)
			return std::nullopt;
	}
	return sum;
}

/// The body that computes `sum` in f32, which matchInt8Sum recognizes.
static Value createScaledSum(
	OpBuilder &b, Location loc, Value x, Value y, const ScaledSum &sum) {
	auto constant = [&](float value) -> Value {
		return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(value));
	};
	auto scale = [&](Value v, float factor) -> Value {
		v = b.create<arith::SIToFPOp>(loc, b.getF32Type(), v);
		return b.create<arith::MulFOp>(loc, v, constant(factor));
	};
	Value v =
		b.create<arith::AddFOp>(loc, scale(x, sum.first), scale(y, sum.second));
	v = b.create<math::RoundEvenOp>(loc, v);
	v = b.create<arith::MaximumFOp>(loc, v, constant(sum.relu ? 0 : -128));
	v = b.create<arith::MinimumFOp>(loc, v, constant(127));
	return b.create<arith::FPToSIOp>(loc, x.getType(), v);
}

bool computes(const ScaledCopy &copy, ArrayRef<int8_t> table) {
	return llvm::all_of(llvm::seq(-128, 128), [&](int x) {
		float v = roundAndClip(x * copy.loadScale);
		v = roundAndClip(v * copy.storeScale);
		return (copy.relu ? std::fmax(v, 0.0f) : v) ==
			table[static_cast<uint8_t>(x)];
	});
}

std::optional<ScaledCopy> fitScaledCopy(ArrayRef<int8_t> table) {
	auto at = [&](int x) -> int { return table[static_cast<uint8_t>(x)]; };
	auto [low, high] = std::minmax_element(table.begin(), table.end());
	bool relu = *low >= 0;
	int top = relu ? *high : std::max<int>(*high, -*low);
	if (top == 0)
		return std::nullopt;
	// A store scale of top / 127 turns the clip of the load into a clip at `top`.
	for (float storeScale : {1.0f, top / 127.0f}) {
		// Every output that is not clipped bounds the slope from both sides.
		double least = -INFINITY, most = INFINITY;
		for (int x = -128; x < 128; ++x) {
			if (x == 0 || at(x) == *low || at(x) == *high)
				continue;
			double a = (at(x) - 0.5) / x, b = (at(x) + 0.5) / x;
			least = std::max(least, std::min(a, b));
			most = std::min(most, std::max(a, b));
		}
		if (!std::isfinite(least) || !std::isfinite(most) || least > most)
			return std::nullopt;
		for (int step : {4, 2, 6, 1, 7}) {
			double slope = least + (most - least) * step / 8;
			ScaledCopy copy{
				static_cast<float>(slope / storeScale), storeScale, relu};
			if (computes(copy, table))
				return copy;
		}
	}
	return std::nullopt;
}

/// The body that computes `copy` in f32, which matchInt8Sum recognizes.
static Value createScaledCopy(
	OpBuilder &b, Location loc, Value x, const ScaledCopy &copy) {
	auto constant = [&](float value) -> Value {
		return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(value));
	};
	auto scale = [&](Value v, float factor, float low) -> Value {
		v = b.create<arith::MulFOp>(loc, v, constant(factor));
		v = b.create<math::RoundEvenOp>(loc, v);
		v = b.create<arith::MaximumFOp>(loc, v, constant(low));
		return b.create<arith::MinimumFOp>(loc, v, constant(127));
	};
	float low = copy.relu ? 0 : -128;
	Value v = b.create<arith::SIToFPOp>(loc, b.getF32Type(), x);
	if (copy.storeScale == 1.0f) {
		v = scale(v, copy.loadScale, low);
	} else {
		v = scale(v, copy.loadScale, -128);
		v = scale(v, copy.storeScale, low);
	}
	return b.create<arith::FPToSIOp>(loc, x.getType(), v);
}

namespace {

/// The tensor that holds the scalar `input`. Null if none does.
static Value getTensor(Value input) {
	if (auto arg = dyn_cast<BlockArgument>(input))
		return cast<linalg::GenericOp>(arg.getOwner()->getParentOp())
			.getDpsInputs()[arg.getArgNumber()];
	auto owner = cast<linalg::GenericOp>(input.getDefiningOp()->getParentOp());
	return owner.getBody()->getTerminator()->getOperand(0) == input
		? owner.getResult(0)
		: nullptr;
}

/// The linalg op before `tensor`, whose dispatch IREE fuses this step into.
static Operation *getFusedProducer(Value tensor) {
	while (isa_and_nonnull<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(
		tensor.getDefiningOp()))
		tensor = tensor.getDefiningOp()->getOperand(0);
	return tensor.getDefiningOp<linalg::LinalgOp>();
}

/// How the loops of `generic` index `input`, which may belong to a generic
/// that only feeds `generic`.
static AffineMap getMap(Value input, linalg::GenericOp generic) {
	auto owner = cast<linalg::GenericOp>(input.getParentBlock()->getParentOp());
	AffineMap map = owner.getIndexingMapsArray().back();
	if (auto arg = dyn_cast<BlockArgument>(input))
		map = owner.getIndexingMapsArray()[arg.getArgNumber()];
	while (owner != generic) {
		OpOperand &use = *owner.getResult(0).use_begin();
		owner = cast<linalg::GenericOp>(use.getOwner());
		map = map.compose(owner.getMatchingIndexingMap(&use));
	}
	return map;
}

// Models often dequantize an i8 value and quantize it again with the same
// scale.
struct RemoveInt8IdentityPattern final : OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp generic, PatternRewriter &rewriter) const override {
		if (!isElementwiseOnTensors(generic))
			return failure();
		std::optional<Int8Function> function =
			matchInt8Function(generic.getBody()->getTerminator()->getOperand(0),
				/*throughProducers=*/true);
		if (!function || function->inputs.size() != 1 ||
			!getMap(function->inputs.front(), generic).isIdentity())
			return failure();
		Value tensor = getTensor(function->inputs.front());
		FailureOr<SmallVector<int8_t>> table = function->tabulate();
		if (!tensor || failed(table) ||
			llvm::any_of(llvm::enumerate(*table), [](auto entry) {
				return static_cast<int8_t>(entry.index()) != entry.value();
			}))
			return failure();
		rewriter.replaceOp(generic, tensor);
		return success();
	}
};

// Rocket takes about 68 cycles to rescale an i8 in f32, and 9 to clamp one.
struct SimplifyInt8StepPattern final : OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	/// Whether `tensor` comes out of a ReLU, usually in a convolution's store.
	static bool isNonNegative(Value tensor) {
		while (isa_and_nonnull<tensor::CollapseShapeOp, tensor::ExpandShapeOp,
			IREE::TensorExt::ComputeBarrierStartOp,
			IREE::TensorExt::ComputeBarrierEndOp>(tensor.getDefiningOp()))
			tensor = tensor.getDefiningOp()->getOperand(0);
		auto producer = tensor.getDefiningOp<linalg::GenericOp>();
		return producer && producer.getNumResults() == 1 &&
			matchReluSource(producer.getBody()->getTerminator()->getOperand(0));
	}

	static std::optional<Int8Function> matchStep(linalg::GenericOp generic) {
		Value result = generic.getBody()->getTerminator()->getOperand(0);
		for (bool throughProducers : {true, false}) {
			std::optional<Int8Function> function =
				matchInt8Function(result, throughProducers);
			if (!function || function->inputs.size() != 1)
				continue;
			auto input = dyn_cast<BlockArgument>(function->inputs.front());
			if (input && !getFusedProducer(getTensor(input)) &&
				getMap(input, generic).isIdentity())
				return function;
		}
		return std::nullopt;
	}

	LogicalResult matchAndRewrite(
		linalg::GenericOp generic, PatternRewriter &rewriter) const override {
		if (!isElementwiseOnTensors(generic) || isStandaloneInt8Sum(generic))
			return failure();
		auto type = cast<RankedTensorType>(generic.getResult(0).getType());
		if (!type.hasStaticShape() || type.getNumElements() < 256)
			return failure();
		std::optional<Int8Function> function = matchStep(generic);
		if (!function)
			return failure();
		FailureOr<SmallVector<int8_t>> entries = function->tabulate();
		if (failed(entries))
			return failure();

		Value tensor = getTensor(cast<BlockArgument>(function->inputs.front()));
		// Entries for inputs that never occur can help the step fit in one pass.
		if (isNonNegative(tensor))
			std::fill(entries->begin() + 128, entries->end(), entries->front());
		Location loc = generic.getLoc();
		std::optional<ScaledCopy> copy = fitScaledCopy(*entries);
		// A table does not beat one op or a ReLU on Rocket.
		if (!copy &&
			(function->ops.size() < 2 || matchReluSource(function->result)))
			return failure();
		Value table;
		if (!copy)
			table = createInt8Table(rewriter, loc, *entries);
		AffineMap identity =
			rewriter.getMultiDimIdentityMap(generic.getNumLoops());
		rewriter.replaceOpWithNewOp<linalg::GenericOp>(generic, type, tensor,
			generic.getDpsInits()[0], ArrayRef<AffineMap>{identity, identity},
			generic.getIteratorTypesArray(),
			[&](OpBuilder &b, Location l, ValueRange args) {
				Value result = copy ? createScaledCopy(b, l, args[0], *copy)
									: lookUpInt8(b, l, table, args[0]);
				b.create<linalg::YieldOp>(l, result);
			});
		return success();
	}
};

// Rocket takes about 75 cycles to add two scaled i8 values in f32. Gemmini adds
// them if they may round first. Otherwise two table lookups replace the f32
// math.
struct SimplifyInt8SumPattern final : OpRewritePattern<linalg::GenericOp> {
	using OpRewritePattern::OpRewritePattern;

	LogicalResult matchAndRewrite(
		linalg::GenericOp generic, PatternRewriter &rewriter) const override {
		if (!computesEachElement(generic) || isStandaloneInt8Sum(generic) ||
			isa<BlockArgument>(
				generic.getBody()->getTerminator()->getOperand(0)))
			return failure();
		auto type = cast<RankedTensorType>(generic.getResult(0).getType());
		if (!type.hasStaticShape() || type.getNumElements() < 256)
			return failure();
		std::optional<Int8Function> function =
			matchInt8Function(generic.getBody()->getTerminator()->getOperand(0),
				/*throughProducers=*/true);
		if (!function || function->inputs.size() != 2)
			return failure();
		SmallVector<Value> tensors;
		SmallVector<AffineMap> maps;
		for (Value input : function->inputs) {
			tensors.push_back(getTensor(input));
			maps.push_back(getMap(input, generic));
		}
		maps.push_back(generic.getIndexingMapsArray().back());
		bool isFused = llvm::any_of(tensors,
			[](Value tensor) { return !tensor || getFusedProducer(tensor); });
		bool mayRound = roundsResidualOperands() && maps[0] == maps[1] &&
			maps[0].isPermutation();
		if (isFused && !mayRound)
			return failure();
		FailureOr<SmallVector<int8_t>> table = function->tabulate();
		if (failed(table))
			return failure();
		Location loc = generic.getLoc();
		if (auto sum =
				mayRound ? fitRoundedSum(*function, *table) : std::nullopt) {
			for (auto [input, tensor] : llvm::zip(function->inputs, tensors))
				if (!tensor)
					return success(succeeded(splitAfter(input, rewriter)));
			for (Value &tensor : tensors) {
				// The addition must not fuse into the dispatch of an operand.
				if (getFusedProducer(tensor))
					tensor =
						rewriter.create<IREE::TensorExt::ComputeBarrierStartOp>(
							loc, tensor);
			}
			// Add in the layout of the operands and transpose the result.
			auto inputType = cast<RankedTensorType>(tensors[0].getType());
			Value init = generic.getDpsInits()[0];
			if (!maps[0].isIdentity())
				init = rewriter.create<tensor::EmptyOp>(
					loc, inputType.getShape(), rewriter.getI8Type());
			auto rounded = rewriter.create<linalg::GenericOp>(loc, inputType,
				tensors, init, SmallVector<AffineMap>(3, maps[2]),
				generic.getIteratorTypesArray(),
				[&](OpBuilder &b, Location l, ValueRange args) {
					b.create<linalg::YieldOp>(
						l, createScaledSum(b, l, args[0], args[1], *sum));
				});
			if (maps[0].isIdentity()) {
				rewriter.replaceOp(generic, rounded);
				return success();
			}
			rewriter.replaceOpWithNewOp<linalg::GenericOp>(generic, type,
				rounded.getResult(0), generic.getDpsInits()[0],
				ArrayRef<AffineMap>{maps[0], maps[2]},
				generic.getIteratorTypesArray(),
				[](OpBuilder &b, Location l, ValueRange args) {
					b.create<linalg::YieldOp>(l, args[0]);
				});
			return success();
		}
		std::optional<ShiftedSum> sum =
			isFused ? std::nullopt : fitShiftedSum(*function, *table);
		if (!sum)
			return failure();

		Value first = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI32TensorAttr(sum->first));
		Value second = rewriter.create<arith::ConstantOp>(
			loc, rewriter.getI32TensorAttr(sum->second));
		rewriter.replaceOpWithNewOp<linalg::GenericOp>(generic, type, tensors,
			generic.getDpsInits()[0], maps, generic.getIteratorTypesArray(),
			[&](OpBuilder &b, Location l, ValueRange args) {
				Value x = lookUpInt8(b, l, first, args[0]);
				Value y = lookUpInt8(b, l, second, args[1]);
				b.create<linalg::YieldOp>(l, createShiftedSum(b, l, *sum, x, y));
			});
		return success();
	}
};

} // namespace

void populateInt8TablePatterns(RewritePatternSet &patterns) {
	patterns.add<RemoveInt8IdentityPattern, SimplifyInt8StepPattern,
		SimplifyInt8SumPattern>(patterns.getContext());
}

} // namespace mlir::iree_compiler::Gemmini
