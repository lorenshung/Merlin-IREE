//===- AttachCompilationInfo.cpp - Pin gemmini codegen pipeline ----------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
//===----------------------------------------------------------------------===//
//
// Walks `linalg.matmul` operations in a module and attaches an
// `iree_codegen.compilation_info` attribute pointing at a custom textual
// pipeline (`iree_codegen.pass_pipeline`) that runs the gemmini recovery
// and ISA-tier lowering inside the dispatch executable.
//
// This is the IREE-blessed plugin extension point for codegen pipelines:
// `MaterializeUserConfigsPass` propagates the `compilation_info`'s
// `translation_info` to the dispatch func, and
// `LLVMCPULowerExecutableTargetPass` calls
// `PipelineAttrInterface::buildPipeline` which parses our textual pipeline
// string and runs the gemmini passes against the dispatch body.
//
// Net effect: `linalg.matmul` reaches the dispatch (via IREE's standard
// outliner), our pipeline runs on it (recovering `gemmini.matmul_tile`,
// bufferizing, lowering to `gemmini.tile_matmul`, then to
// `gemmini.intr.*`), and the GemminiToLLVMIR translation interface
// produces `llvm.intr.riscv.*` calls that the RISC-V backend lowers to
// custom-3 RoCC opcodes.
//
//===----------------------------------------------------------------------===//

#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ConvLoop.h"
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Passes.h"

#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUDialect.h"
#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUTypes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtTypes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "llvm/Support/raw_ostream.h"
#include <numeric>

namespace mlir::iree_compiler::Gemmini {

// 2026-05-26 Opt#E: enable native tile_conv path. AttachCompilationInfo
// now tags conv-shaped linalg.generic ops with the same textual codegen
// pipeline as matmuls; LowerBufferizedLinalgConvToTileConv in
// LowerTileToISA.cpp then fires inside the dispatch executable to rewrite
// the bufferized 6-loop conv (plus its bias-add + rescale chain) into a
// single gemmini.tile_conv. Requires `--iree-global-opt-convert-conv2d-to-
// img2col` to be REMOVED from the preprocessing pipeline so convs survive
// to this point as linalg.generic 6-loop ops.
static constexpr bool kAttachOnConv2D = true;

static bool hasGemminiMatmulElementTypes(
	Value lhs, Value rhs, Value out, bool enableFP8Matmul) {
	auto lhsType = dyn_cast<ShapedType>(lhs.getType());
	auto rhsType = dyn_cast<ShapedType>(rhs.getType());
	auto outType = dyn_cast<ShapedType>(out.getType());
	if (!lhsType || !rhsType || !outType)
		return false;

	Type lhsElemType = lhsType.getElementType();
	Type rhsElemType = rhsType.getElementType();
	Type outElemType = outType.getElementType();
	bool isInt8Path = lhsElemType.isSignlessInteger(8) &&
		rhsElemType.isSignlessInteger(8) && outElemType.isSignlessInteger(32);
	bool isFP8Path = enableFP8Matmul && isa<Float8E4M3FNType>(lhsElemType) &&
		isa<Float8E4M3FNType>(rhsElemType) &&
		(outElemType.isBF16() || outElemType.isF32());
	return isInt8Path || isFP8Path;
}

static bool hasGemminiConvElementTypes(Value input, Value filter, Value out) {
	auto inputType = dyn_cast<ShapedType>(input.getType());
	auto filterType = dyn_cast<ShapedType>(filter.getType());
	auto outType = dyn_cast<ShapedType>(out.getType());
	return inputType && filterType && outType &&
		inputType.getElementType().isSignlessInteger(8) &&
		filterType.getElementType().isSignlessInteger(8) &&
		outType.getElementType().isSignlessInteger(32);
}

static bool looksLikeConv2DGeneric(linalg::GenericOp op) {
	auto iters = op.getIteratorTypesArray();
	if (iters.size() != 6)
		return false;
	int nParallel = 0, nReduction = 0;
	for (auto kind : iters) {
		if (kind == utils::IteratorType::parallel)
			++nParallel;
		else if (kind == utils::IteratorType::reduction)
			++nReduction;
	}
	if (nParallel != 3 || nReduction != 3)
		return false;
	auto maps = op.getIndexingMapsArray();
	if (maps.size() != 3 && maps.size() != 5)
		return false;
	if (maps.back().getNumResults() != 3)
		return false;
	return true;
}

// Opt#G — yolov8n's `matmul_like_*` 4D-QDQ form. 1×1 convs that have been
// img2col'd (so the kh/kw dims are gone, leaving 3 parallel iters for
// f/h/w and 1 reduction for c) but NOT yet flattened to a 2D matmul. 5
// ins (feat, weight, zp_feat, zp_weight, [optional bias]) with the
// canonical extsi/subi-zp/extsi/subi-zp/muli/addi/yield body.
//
// Without attaching the gemmini pipeline here, these dispatches stay on
// scalar CPU codegen at ~50–170M cycles each (matmul_like_32x6400x32
// alone is 167M).
static bool looksLikeMatmulLikeGeneric(linalg::GenericOp op) {
	auto iters = op.getIteratorTypesArray();
	if (iters.size() != 4)
		return false;
	int nParallel = 0, nReduction = 0;
	for (auto kind : iters) {
		if (kind == utils::IteratorType::parallel)
			++nParallel;
		else if (kind == utils::IteratorType::reduction)
			++nReduction;
	}
	if (nParallel != 3 || nReduction != 1)
		return false;
	auto maps = op.getIndexingMapsArray();
	// 5 maps: feat, weight, zp_feat, zp_weight, out. (Also accept 3 maps in
	// case IREE has already folded the zeros.)
	if (maps.size() != 3 && maps.size() != 5)
		return false;
	if (maps.back().getNumResults() != 3)
		return false;
	// 2D weight + 3D feature map — matmul-like shape.
	if (op.getNumDpsInputs() < 2 || op.getNumDpsInits() != 1)
		return false;
	auto featTy = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
	auto wTy = dyn_cast<RankedTensorType>(op.getDpsInputs()[1].getType());
	auto outTy = dyn_cast<RankedTensorType>(op.getDpsInits()[0].getType());
	if (!featTy || !wTy || !outTy)
		return false;
	if (featTy.getRank() != 3 || wTy.getRank() != 2 || outTy.getRank() != 3)
		return false;
	if (!featTy.getElementType().isSignlessInteger(8))
		return false;
	if (!wTy.getElementType().isSignlessInteger(8))
		return false;
	if (!outTy.getElementType().isSignlessInteger(32))
		return false;
	return true;
}

// Textual pipeline that runs inside the dispatch executable. The string is
// parsed by `PassPipelineAttr::buildPipeline` via MLIR's
// `parsePassPipeline`, and `LLVMCPULowerExecutableTargetPass` invokes that
// against a `func::FuncOp`-rooted `OpPassManager`. So the pipeline string
// must NOT wrap with `builtin.module(func.func(...))` — the passes here
// directly receive a func-level OpPassManager.
//
// Order matters:
//   1. IREE bufferization (linalg.matmul tensor → memref).
//   2. Lower the bufferized linalg.matmul down to memref ISA-tier ops
//      (gemmini.tile_matmul). Skipping the gemmini.* tensor-tier — those
//      exist only for the host-IR debug path (lowerBackToIREE=true) and
//      don't implement BufferizableOpInterface.
//   3. Strip the HAL descriptor_type memory-space (so the LLVM type
//      converter can lower memrefs to plain integer address spaces — same
//      placement as IREE's own LLVMCPU codegen pipeline,
//      LLVMCPU/Passes.cpp:638).
//   4. Legalize the tile-level memref ops onto `gemmini.intr.*` RoCC
//      intrinsic ops. The Phase-4 hardware descriptor (DIM, ADDR_LEN, …)
//      is formatted into the pass-options braces of this step.
//      The IREE LLVM-CPU codegen pipeline then runs its standard
//      `convert-to-llvm` after our pipeline returns, and the
//      `gemmini.intr.*` ops travel through the GemminiToLLVMIR translation
//      interface to become `llvm.intr.riscv.*` calls.
static std::string buildGemminiDispatchPipeline(int64_t dim, int64_t addrLen,
	int64_t accRows, int64_t bankRows, int64_t elemBits, int64_t accBits,
	int64_t mxFormat, llvm::StringRef commandIssue, int64_t mmioBase,
	int64_t dataflow, bool loopWs, bool dispatchDebug) {
	std::string result;
	llvm::raw_string_ostream os(result);
	if (loopWs)
		os << "gemmini-select-workgroup-tile,";
	os << "iree-codegen-tile-and-distribute-to-workgroups-using-forall-op,"
		  "iree-codegen-bufferize-dispatch-tensor-load-store,"
		  "iree-codegen-combine-result-layout-transformation,"
		  "canonicalize,cse,iree-codegen-propagate-dispatch-size-bounds,"
		  "iree-codegen-forall-to-for,"
		  "iree-codegen-llvmcpu-bufferization-pipeline,"
		  "gemmini-lower-tile-to-isa{dataflow=" << dataflow << "},"
		  "canonicalize,"
		  "cse,"
		  "iree-codegen-erase-hal-descriptor-type-from-memref,"
		  "merlin-gemmini-legalize-for-llvm-export{dim="
	   << dim << " addr-len=" << addrLen << " acc-rows=" << accRows
	   << " bank-rows=" << bankRows << " elem-bits=" << elemBits
	   << " acc-bits=" << accBits << " mx-format=" << mxFormat
	   << " command-issue=" << commandIssue
	   << " loop-ws=" << (loopWs ? "true" : "false")
	   << " dispatch-debug=" << (dispatchDebug ? "true" : "false") << "},";
	// Only insert the MMIO step when the user opts in. The default
	// (commandIssue="rocc") preserves Phase 1-4 behavior byte-identically:
	// gemmini.intr.* ops survive into the LLVM-IR translation interface
	// where they become llvm.intr.riscv.* (custom-3 RoCC instructions).
	if (commandIssue.equals_insensitive("mmio")) {
		os << "gemmini-lower-intr-to-mmio{mmio-base=" << mmioBase << "},";
	}
	os << "canonicalize,cse";
	return result;
}

namespace {

// Build a minimal `iree_codegen.compilation_info` pinning the textual pipeline
// above. The lowering config carries a `distribution` tile-sizes entry that
// caps the per-workgroup M dim at `dim` (=16). This makes IREE's dispatch
// distributor split a matmul with M > dim into ceil(M/dim) workgroups, each
// computing a 16-row slice of the output.
//
// Why this is needed: the plugin's `spTiledMatmulWs` codegen (called from
// `tiledMatmulOuter` once per outer (i0,j0,k0) iteration) emits, *for each
// inner tile triple*, a block of [MVIN-A x tileI*tileK, MVIN-B x tileK*tileJ,
// MVIN-D x tileI*tileJ, COMPUTEs x tileI*tileJ*tileK, MVOUTs x tileI*tileJ].
// When tileI > 1 (e.g., dronet conv1's M=3136 picks tileI=16 via the autotile
// loop), one inner-tile triple issues 16x more compute commands than the
// accumulator's drain rate can absorb between MVOUTs, and the Gemmini RoCC
// command queue deadlocks on FireSimGemminiAndOPUShuttleConfig. mlp_wide is
// unaffected because all its matmuls have M = dim = 16 -> tileI = 1.
//
// Capping the workgroup at M=dim forces every dispatch to enter the
// `spTiledMatmulWs(tileI=1, ...)` path that mlp_wide already exercises
// successfully. The IREE dispatch distributor splits the matmul across
// output workgroups. Divisor tiles also bound N and avoid partial tiles;
// the reduction dimension remains whole.
static constexpr int64_t kNoWorkgroupTiles = 0;

// M and N bound for accumulator tiles that need a stack temporary. Matches the
// max-tile option of gemmini-select-workgroup-tile.
static constexpr int64_t kMaxStackTile = 64;

static IREE::Codegen::CompilationInfoAttr buildCompilationInfo(
	MLIRContext *ctx, StringRef pipelineString, int64_t dim,
    int64_t nTile = 0) {
	Attribute pipelineAttr =
		IREE::Codegen::PassPipelineAttr::get(ctx, pipelineString);
	// Use the auto-generated AttrDef::get that takes the pipelineAttr as a
	// generic Attribute (so we can plug in our PipelineAttrInterface impl
	// rather than the DispatchLoweringPassPipeline enum).
	auto translationInfo =
		IREE::Codegen::TranslationInfoAttr::get(ctx, pipelineAttr,
			/*codegenSpec=*/SymbolRefAttr(),
			/*workgroupSize=*/ArrayRef<int64_t>{},
			/*subgroupSize=*/int64_t(0),
			/*configuration=*/DictionaryAttr());
	// Workgroup distribution tile sizes: [M=dim, N=0 (no tile), K=0 (no tile)].
	// The "distribution" key is the workgroup-level tiling level recognised by
	// `IREE::CPU::LoweringConfigAttr::getWorkgroupTileSizes()` (see
	// `IREECPUAttrs.cpp:216` -> `TilingLevel::DistributionTiles`).
	auto distTilingLevel = IREE::Codegen::LoweringConfigTilingLevelAttr::get(
		ctx, /*sizes=*/ArrayRef<int64_t>{dim, nTile, 0},
		/*interchange=*/ArrayRef<int64_t>{},
		/*scalableFlags=*/ArrayRef<bool>{});
	SmallVector<NamedAttribute> items;
	items.emplace_back(StringAttr::get(ctx, "distribution"), distTilingLevel);
	auto loweringConfig = IREE::CPU::LoweringConfigAttr::get(ctx, items);
	return IREE::Codegen::CompilationInfoAttr::get(
		ctx, loweringConfig, translationInfo);
}

#define GEN_PASS_DEF_GEMMINIATTACHCOMPILATIONINFOPASS
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Passes.h.inc"

struct GemminiAttachCompilationInfoPass final
	: impl::GemminiAttachCompilationInfoPassBase<
		  GemminiAttachCompilationInfoPass> {
	using Base = impl::GemminiAttachCompilationInfoPassBase<
		GemminiAttachCompilationInfoPass>;
	using Base::Base;

	explicit GemminiAttachCompilationInfoPass(
		const GemminiTransformOptions &transformOpts) {
		enableFP8Matmul = transformOpts.enableFP8Matmul;
		this->dataflow = static_cast<int64_t>(transformOpts.defaultDataflow);
		this->dim = transformOpts.target.dim;
		this->addrLen = transformOpts.target.addrLen;
		this->accRows = transformOpts.target.accRows;
		this->bankRows = transformOpts.target.bankRows;
		this->elemBits = transformOpts.target.elemBits;
		this->accBits = transformOpts.target.accBits;
		this->mxFormat = static_cast<int64_t>(transformOpts.target.mxFormat);
		this->commandIssue =
			(transformOpts.target.commandIssue == CommandIssue::MMIO) ? "mmio"
																	  : "rocc";
		this->mmioBase = transformOpts.target.mmioBase;
		this->loopWs = transformOpts.target.useLoopWs;
		this->dispatchDebug = transformOpts.target.dispatchDebug;
	}

	void runOnOperation() override {
		// The pass pipeline encoded below is materialized only later, while
		// executable translation may already be inside a pass-manager worker.
		// Load Gemmini now at the ordinary post-global-optimization hook so
		// those dynamically materialized passes can create gemmini.* ops
		// without trying to load a dialect from inside an active pipeline.
		getContext().getOrLoadDialect<GemminiDialect>();
		FunctionOpInterface func = getOperation();
		std::string pipelineString =
			buildGemminiDispatchPipeline(this->dim.getValue(),
				this->addrLen.getValue(), this->accRows.getValue(),
				this->bankRows.getValue(), this->elemBits.getValue(),
				this->accBits.getValue(), this->mxFormat.getValue(),
				this->commandIssue.getValue(), this->mmioBase.getValue(),
				this->dataflow.getValue(), this->loopWs.getValue(),
				this->dispatchDebug.getValue());
		IREE::Codegen::CompilationInfoAttr info = buildCompilationInfo(
			&getContext(), pipelineString, this->dim.getValue());
		// Attach to named linalg.matmul ops AND to linalg.generic ops that
		// implement ContractionOpInterface (matmul-shaped generics produced
		// by IREE's GlobalOptimization pipeline before generalization is
		// disabled). Other linalg.generic ops (e.g. fills, elementwise)
		// don't trigger our pipeline.
		func.walk([&](Operation *op) {
			if (auto matmul = dyn_cast<linalg::MatmulOp>(op)) {
				if (matmul.getNumDpsInputs() == 2 &&
					matmul.getNumDpsInits() == 1 &&
					hasGemminiMatmulElementTypes(matmul.getDpsInputs()[0],
						matmul.getDpsInputs()[1], matmul.getDpsInits()[0],
						enableFP8Matmul)) {
					// Bound both output dimensions of a static named matmul.
                    // Exact divisors avoid dynamic
                    // partial tiles in this Gemmini pipeline.
                    auto bounds = matmul.getStaticLoopRanges();
                    if (bounds.size() == 3 && bounds[0] > 0 && bounds[1] > 0) {
                      auto tiledInfo = buildCompilationInfo(&getContext(),
                          pipelineString, std::gcd(bounds[0], this->dim.getValue()),
                          std::gcd(bounds[1], this->dim.getValue()));
                      setCompilationInfo(op, tiledInfo);
                    } else {
                      op->emitError("Gemmini static matmul tiling requires static M/N");
                      signalPassFailure();
                    }
				}
				return;
			}
			if (auto batched = dyn_cast<linalg::BatchMatmulOp>(op)) {
				if (!batched.hasUserDefinedMaps() &&
					hasGemminiMatmulElementTypes(batched.getDpsInputs()[0],
						batched.getDpsInputs()[1], batched.getDpsInits()[0],
						/*enableFP8Matmul=*/false) &&
					fitsBatchLoop(
						cast<ShapedType>(batched.getDpsInits()[0].getType())))
					setCompilationInfo(op,
						buildCompilationInfo(
							&getContext(), pipelineString, kNoWorkgroupTiles));
				return;
			}
			if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
				if (generic->hasAttr(kZeroPadAttr) ||
					isStandaloneInt8Sum(generic) || matchInt8MaxPool(generic) ||
					(matchWindowedMatmul(generic) &&
						isZeroFilled(generic.getDpsInits()[0]))) {
					setCompilationInfo(op,
						buildCompilationInfo(
							&getContext(), pipelineString, kNoWorkgroupTiles));
					return;
				}
				// Matmul-shaped generic (M×K · K×N).
				if (generic.getNumDpsInputs() >= 2 &&
					generic.getNumDpsInits() == 1 &&
					linalg::isaContractionOpInterface(generic) &&
					hasGemminiMatmulElementTypes(generic.getDpsInputs()[0],
						generic.getDpsInputs()[1], generic.getDpsInits()[0],
						enableFP8Matmul)) {
					setCompilationInfo(op, info);
					return;
				}
				// Conv2D-shaped generic. ConvertToGemmini will
				// rewrite it to gemmini.conv2d → tile_matmul →
				// loop_conv_ws RoCC opcodes inside the dispatch.
				// MaterializeUserConfigsPass propagates this
				// compilation_info to the dispatch func.
				if (kAttachOnConv2D && looksLikeConv2DGeneric(generic) &&
					generic.getNumDpsInputs() >= 2 &&
					generic.getNumDpsInits() == 1 &&
					hasGemminiConvElementTypes(generic.getDpsInputs()[0],
						generic.getDpsInputs()[1], generic.getDpsInits()[0])) {
					setCompilationInfo(op,
						buildCompilationInfo(
							&getContext(), pipelineString, kNoWorkgroupTiles));
					return;
				}
				// Opt#G — yolov8n matmul_like_* 4D-QDQ form (img2col'd
				// 1×1 convs). The inside-dispatch pipeline plus the
				// `CanonicalizeSwappedMatmulLikeGeneric` pattern in
				// LowerTileToISA take it from there.
				if (looksLikeMatmulLikeGeneric(generic)) {
					setCompilationInfo(op, info);
					return;
				}
			}
		});
	}

  private:
	bool enableFP8Matmul = false;
};

static bool startsWithFoldableRequant(Value acc) {
	std::optional<Int8Requant> requant = matchInt8Requant(acc);
	if (!requant)
		return false;
	ArrayRef<Operation *> ops = requant->ops;
	return llvm::all_of(llvm::zip(ops.drop_back(), ops.drop_front()),
		[](auto pair) {
			return std::get<0>(pair)->getNextNode() == std::get<1>(pair);
		});
}

static bool isReadOnlyDispatchInput(Value value) {
	auto load =
		value.getDefiningOp<IREE::TensorExt::DispatchTensorLoadOp>();
	if (!load)
		return false;
	auto type = dyn_cast<IREE::TensorExt::DispatchTensorType>(
		load.getSource().getType());
	return type && type.getAccess() == IREE::TensorExt::TensorAccess::ReadOnly;
}

static bool writesDirectlyToOutput(linalg::MatmulOp matmul) {
	Value acc = matmul->getResult(0);
	for (bool sawBias = false;;) {
		if (llvm::none_of(acc.getUsers(), llvm::IsaPred<linalg::LinalgOp>))
			return !sawBias && acc.hasOneUse() &&
				isa<IREE::TensorExt::DispatchTensorStoreOp>(*acc.user_begin());
		if (!acc.hasOneUse())
			return false;
		auto generic = dyn_cast<linalg::GenericOp>(*acc.user_begin());
		if (!generic || generic.getNumDpsInits() != 1 ||
			generic.getNumLoops() != generic.getNumParallelLoops())
			return false;
		OpOperand &use = *acc.use_begin();
		if (!generic.isDpsInput(&use) ||
			!generic.getMatchingIndexingMap(&use).isIdentity() ||
			!generic.getIndexingMapsArray().back().isIdentity())
			return false;
		Block &body = generic.getRegion().front();
		Type outType = getElementTypeOrSelf(generic->getResult(0).getType());
		if (!sawBias && outType.isInteger(32) &&
			llvm::hasSingleElement(body.without_terminator()) &&
			isa<arith::AddIOp>(body.front())) {
			sawBias = true;
			acc = generic->getResult(0);
			continue;
		}
		if (!outType.isInteger(8) ||
			!startsWithFoldableRequant(
				body.getArgument(use.getOperandNumber())))
			return false;
		for (OpOperand *input : generic.getDpsInputOperands())
			if (input != &use && !isReadOnlyDispatchInput(input->get()))
				return false;
		Value result = generic->getResult(0);
		return result.hasOneUse() &&
			isa<IREE::TensorExt::DispatchTensorStoreOp>(*result.user_begin());
	}
}

// IREE fuses `acc + bias` into the epilogue of a matmul.
static void splitBiasAddFromEpilogue(linalg::MatmulOp matmul) {
	Value acc = matmul->getResult(0);
	if (!acc.hasOneUse())
		return;
	OpOperand &use = *acc.use_begin();
	auto epilogue = dyn_cast<linalg::GenericOp>(use.getOwner());
	if (!epilogue || !epilogue.isDpsInput(&use) ||
		epilogue.getNumDpsInits() != 1 || epilogue.getNumLoops() != 2 ||
		epilogue.getNumParallelLoops() != 2 ||
		!epilogue.getMatchingIndexingMap(&use).isIdentity() ||
		llvm::hasSingleElement(epilogue.getBody()->without_terminator()))
		return;
	BlockArgument accArg = epilogue.getMatchingBlockArgument(&use);
	if (!accArg.hasOneUse())
		return;
	auto add = dyn_cast<arith::AddIOp>(*accArg.user_begin());
	if (!add)
		return;
	auto biasArg = dyn_cast<BlockArgument>(
		add.getLhs() == accArg ? add.getRhs() : add.getLhs());
	if (!biasArg || biasArg.getOwner() != epilogue.getBody() ||
		biasArg == accArg || !biasArg.hasOneUse() ||
		biasArg.getArgNumber() >= epilogue.getNumDpsInputs())
		return;
	OpOperand *bias = epilogue.getDpsInputOperand(biasArg.getArgNumber());
	AffineMap biasMap = epilogue.getMatchingIndexingMap(bias);
	OpBuilder builder(epilogue);
	if (!biasMap.isIdentity() &&
		biasMap != AffineMap::get(2, 0, {builder.getAffineDimExpr(1)},
					   builder.getContext()))
		return;

	Location loc = epilogue.getLoc();
	auto accType = cast<RankedTensorType>(acc.getType());
	Value empty = builder.create<tensor::EmptyOp>(
		loc, accType.getShape(), accType.getElementType());
	AffineMap identity = builder.getMultiDimIdentityMap(2);
	Value biased =
		builder
			.create<linalg::GenericOp>(loc, accType, ValueRange{acc, bias->get()},
				empty, ArrayRef<AffineMap>{identity, biasMap, identity},
				epilogue.getIteratorTypesArray(),
				[](OpBuilder &b, Location l, ValueRange args) {
					Value sum = b.create<arith::AddIOp>(l, args[0], args[1]);
					b.create<linalg::YieldOp>(l, sum);
				})
			.getResult(0);

	SmallVector<Value> inputs = epilogue.getDpsInputs();
	SmallVector<AffineMap> maps = epilogue.getIndexingMapsArray();
	inputs[use.getOperandNumber()] = biased;
	unsigned biasIndex = biasArg.getArgNumber();
	add.replaceAllUsesWith(accArg);
	add.erase();
	inputs.erase(inputs.begin() + biasIndex);
	maps.erase(maps.begin() + biasIndex);
	auto rebuilt = builder.create<linalg::GenericOp>(loc,
		epilogue.getResultTypes(), inputs, epilogue.getDpsInits(), maps,
		epilogue.getIteratorTypesArray());
	rebuilt.getRegion().takeBody(epilogue.getRegion());
	rebuilt.getBody()->eraseArgument(biasIndex);
	epilogue->replaceAllUsesWith(rebuilt);
	epilogue.erase();
}

// Exact divisors keep every workgroup the same static size.
static int64_t largestDivisorUpTo(int64_t value, int64_t bound) {
	for (int64_t d = std::min(value, bound); d > 1; --d)
		if (value % d == 0)
			return d;
	return 1;
}

// Runs every batch in one dispatch. Leaving the loop to workgroup distribution
// would call the function once per batch and fence each call.
static LogicalResult loopOverBatches(linalg::BatchMatmulOp op) {
	op->removeAttr("lowering_config");
	auto keepsBatchFirst = [](AffineMap map) {
		return map.isPermutation() && map.getDimPosition(0) == 0;
	};
	Operation *root = op;
	while (root->hasOneUse()) {
		OpOperand &use = *root->getResult(0).use_begin();
		auto next = dyn_cast<linalg::GenericOp>(use.getOwner());
		if (!next || next.getNumDpsInits() != 1 ||
			next.getNumLoops() != next.getNumParallelLoops() ||
			!keepsBatchFirst(next.getMatchingIndexingMap(&use)) ||
			!keepsBatchFirst(next.getIndexingMapsArray().back()))
			break;
		root = next;
	}

	MLIRContext *ctx = op.getContext();
	auto func = op->getParentOfType<FunctionOpInterface>();
	IRRewriter rewriter(ctx);
	rewriter.setInsertionPoint(root);
	scf::SCFTilingOptions tiling;
	tiling.setTileSizes({rewriter.getIndexAttr(1)});
	scf::SCFTileAndFuseOptions options;
	options.setTilingOptions(tiling);
	FailureOr<scf::SCFTileAndFuseResult> tiled =
		scf::tileConsumerAndFuseProducersUsingSCF(
			rewriter, cast<TilingInterface>(root), options);
	if (failed(tiled))
		return failure();
	for (OpResult result : root->getResults())
		rewriter.replaceAllUsesWith(result, tiled->replacements[result]);

	func.walk([&](linalg::BatchMatmulOp unit) {
		rewriter.setInsertionPoint(unit);
		Location loc = unit.getLoc();
		SmallVector<Value> flat;
		for (Value operand : unit->getOperands()) {
			auto type = cast<RankedTensorType>(operand.getType());
			flat.push_back(tensor::createCanonicalRankReducingExtractSliceOp(
				rewriter, loc, operand,
				RankedTensorType::get(
					type.getShape().drop_front(), type.getElementType())));
		}
		auto product = rewriter.create<linalg::MatmulOp>(
			loc, flat[2].getType(), ValueRange{flat[0], flat[1]}, flat[2]);
		rewriter.replaceOp(unit,
			tensor::createCanonicalRankReducingInsertSliceOp(rewriter, loc,
				product->getResult(0), unit.getDpsInits()[0]));
	});
	linalg::ControlDropUnitDims control;
	control.rankReductionStrategy = linalg::ControlDropUnitDims::
		RankReductionStrategy::ExtractInsertSlice;
	RewritePatternSet unitDims(ctx);
	linalg::populateFoldUnitExtentDimsPatterns(unitDims, control);
	walkAndApplyPatterns(func, std::move(unitDims));
	RewritePatternSet patterns(ctx);
	linalg::populateFoldUnitExtentDimsCanonicalizationPatterns(
		patterns, control);
	linalg::populateSwapExtractSliceWithFillPatterns(patterns);
	tensor::populateMergeConsecutiveInsertExtractSlicePatterns(patterns);
	return applyPatternsGreedily(func, std::move(patterns));
}

#define GEN_PASS_DEF_GEMMINISELECTWORKGROUPTILEPASS
#include "compiler/src/merlin/Dialect/Gemmini/Transforms/Passes.h.inc"

struct GemminiSelectWorkgroupTilePass final
	: impl::GemminiSelectWorkgroupTilePassBase<GemminiSelectWorkgroupTilePass> {
	using Base::Base;

	void runOnOperation() override {
		SmallVector<linalg::BatchMatmulOp> batched;
		getOperation()->walk([&](linalg::BatchMatmulOp op) {
			if (op.hasPureTensorSemantics() && getLoweringConfig(op))
				batched.push_back(op);
		});
		if (batched.size() == 1) {
			if (failed(loopOverBatches(batched.front())))
				signalPassFailure();
			return;
		}
		SmallVector<linalg::MatmulOp> matmuls;
		getOperation()->walk([&](linalg::MatmulOp op) {
			if (op.hasPureTensorSemantics() && getLoweringConfig(op))
				matmuls.push_back(op);
		});
		// Several matmuls in one dispatch share one workgroup loop.
		if (matmuls.size() != 1)
			return;
		linalg::MatmulOp op = matmuls.front();
		auto bounds = op.getStaticLoopRanges();
		if (ShapedType::isDynamic(bounds[0]) || ShapedType::isDynamic(bounds[1]))
			return;
		splitBiasAddFromEpilogue(op);
		SmallVector<int64_t> tile{0, 0, 0};
		if (!writesDirectlyToOutput(op))
			tile = {largestDivisorUpTo(bounds[0], maxTile),
				largestDivisorUpTo(bounds[1], maxTile), 0};
		MLIRContext *ctx = &getContext();
		NamedAttribute distribution(StringAttr::get(ctx, "distribution"),
			IREE::Codegen::LoweringConfigTilingLevelAttr::get(
				ctx, tile, ArrayRef<int64_t>{}, ArrayRef<bool>{}));
		setLoweringConfig(
			op, IREE::CPU::LoweringConfigAttr::get(ctx, {distribution}));
	}
};

} // namespace

bool fitsBatchLoop(ShapedType product) {
	return product.getRank() == 3 && product.hasStaticShape() &&
		product.getDimSize(0) > 1 && product.getDimSize(1) <= kMaxStackTile &&
		product.getDimSize(2) <= kMaxStackTile;
}

std::unique_ptr<Pass> createGemminiSelectWorkgroupTilePass() {
	return std::make_unique<GemminiSelectWorkgroupTilePass>();
}

std::unique_ptr<Pass> createGemminiAttachCompilationInfoPass() {
	return std::make_unique<GemminiAttachCompilationInfoPass>();
}

std::unique_ptr<Pass> createGemminiAttachCompilationInfoPassWithOptions(
	const GemminiTransformOptions &options) {
	return std::make_unique<GemminiAttachCompilationInfoPass>(options);
}

} // namespace mlir::iree_compiler::Gemmini
