// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package passes implements compile-time IR pattern-matching and fusion passes for
// the Pure-Go CUDA backend (`compute-cuda`).
//
// # Execution Lifecycle
//
// All passes registered in this package run strictly once during graph compilation
// (`Builder.Compile()`, once per compiled function / closure) and **never** during
// `Executable.Execute()`. During compilation, `cudabackend` constructs a lightweight,
// driver-free view of the function's SSA graph (`Graph` / `Node`), invokes `passes.Run`,
// and applies the mutated graph and emitted fusion metadata (`State`) back before
// last-use analysis, constant-expression hoisting, and CUDA Graph planning.
//
// Passes execute in descending priority order (higher priority runs first), with
// dead-code elimination (`State.PruneDead`) automatically re-run after each pass
// that modifies the graph:
//   - 100: ScalarBroadcastFold
//   - 90: FuseActMul
//   - 88: FuseConvBiasAct
//   - 85: FuseSiblingDense
//   - 80: FuseLayerNormResidual
//   - 75: FuseDecomposedNorm (fuses decomposed trailing-axis L2Norm / RMSNorm into FusedLayerNorm)
//   - 70: FuseAttentionQKVPrep (fuses Q/K RMSNorm + shared-cos/sin RoPE + layout transpose + K/V cache DUS)
//   - 60: FuseElementwiseSubgraphs (vertical/diamond/multi-output ElemVM + horizontal batching)
//   - 58: FuseElemVMReduce (fuses ElemVM or standalone elementwise ops into downstream Reduce*)
//   - 55: FuseSiblingSlices
package passes

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

const (
	// MaxHoistSingleTensorBytes is the maximum single constant-expression tensor size
	// eligible for compile-time constant hoisting (avoids caching giant broadcasts).
	MaxHoistSingleTensorBytes = 1 << 20 // 1 MiB

	// MaxHoistTotalBytes is the maximum total hoisted VRAM per compiled executable.
	MaxHoistTotalBytes = 32 << 20 // 32 MiB

	// MaxHoistWeightSingleTensorBytes is the per-tensor limit for compact weight preprocessing
	// (e.g. OIHW->OHWI filter transposes and 4-bit/8-bit packed-weight nibble swaps).
	MaxHoistWeightSingleTensorBytes = 16 << 20 // 16 MiB
)

// IsCompactWeightPreprocOp reports whether an op on Uint8/Int8 tensors represents compact
// packed-weight preprocessing (e.g. MatMulBnb4 nibble swap) eligible for compile-time hoisting
// up to MaxHoistWeightSingleTensorBytes.
func IsCompactWeightPreprocOp(opType compute.OpType, dt dtypes.DType) bool {
	if dt != dtypes.Uint8 && dt != dtypes.Int8 {
		return false
	}
	switch opType {
	case compute.OpTypeBitwiseOr, compute.OpTypeBitwiseAnd,
		compute.OpTypeShiftRightLogical, compute.OpTypeShiftLeft:
		return true
	default:
		return false
	}
}

// LayerNormResidualMode selects whether FusedLayerNorm folds a pre-norm, post-norm, gated, or sandwich-norm op.
const (
	LayerNormResidualNone             uint32 = 0
	LayerNormResidualPre              uint32 = 1 // FusedLayerNorm(x + residual)
	LayerNormResidualPost             uint32 = 2 // FusedLayerNorm(x) + residual
	LayerNormResidualPreWriteSum      uint32 = 3 // sum = x + residual (written to sum_out) AND FusedLayerNorm(sum)
	LayerNormResidualPostSiLUGate     uint32 = 4 // FusedLayerNorm(x) * SiLU(gate)
	LayerNormResidualPostNorm         uint32 = 5 // RMSNorm(RMSNorm(x, g1) + residual, g2)
	LayerNormResidualPostNormWriteSum uint32 = 6 // sum = RMSNorm(x, g1) + residual (written to sum_out) AND RMSNorm(sum, g2)
	LayerNormResidualPreSiLUGateGroup uint32 = 7 // RMSNorm_grouped(x * SiLU(z), NumGroups, eps) * gamma (Dory2.0 GDP)
)

// IsLayerNormWriteSum reports whether mode writes a secondary residual-sum output buffer.
func IsLayerNormWriteSum(mode uint32) bool {
	return mode == LayerNormResidualPreWriteSum || mode == LayerNormResidualPostNormWriteSum
}

// BroadcastInDimParams holds immutable parameters for OpTypeBroadcastInDim.
type BroadcastInDimParams struct {
	BroadcastAxes []int
}

// GetBroadcastAxes returns the broadcast axis mapping (shared with dynamicBroadcastInDimParams).
func (p BroadcastInDimParams) GetBroadcastAxes() []int { return p.BroadcastAxes }

// BroadcastAxesProvider is implemented by both BroadcastInDimParams and dynamicBroadcastInDimParams.
type BroadcastAxesProvider interface {
	GetBroadcastAxes() []int
}

// AxisProvider is implemented by dynamicDimSizeParams so passes can inspect/rewire
// OpTypeDynamicDimensionSize consumers when absorbing intermediate nodes.
type AxisProvider interface {
	GetAxis() int
}

// TransposePermInfo is implemented by cudabackend's transposeParams.
type TransposePermInfo interface {
	GetPermutation() []int
}

// TransposeEpilogueMutator is implemented by cudabackend's transposeParams so
// FuseTransposeEpilogue can attach an optional pre-transpose column scale (Mul)
// and/or post-transpose residual (Add) directly to a batched 2D Transpose node.
type TransposeEpilogueMutator interface {
	TransposePermInfo
	HasTransposeScale() bool
	HasTransposeResidual() bool
	WithTransposeScale(inputIdx int) any
	WithTransposeResidual(inputIdx int) any
}

// RoPEParamsInfo is implemented by cudabackend's fusedRoPEParams.
type RoPEParamsInfo interface {
	RoPEParams() (seqAxis, dimStart int, interleaved, inverse bool)
}

// QuantizedDenseGGMLInfo is implemented by cudabackend's fusedQuantizedDenseParams so
// FuseSiblingDense can safely merge sibling constant-weight GGML projections without
// importing root-package types.
type QuantizedDenseGGMLInfo interface {
	GGMLSiblingMergeInfo() (ggmlType compute.GGMLQuantType, layout compute.DenseLayout, quantizedMatmul bool, ok bool)
}

// QuantizedDenseBiasActMutator is implemented by cudabackend's fusedQuantizedDenseParams
// so FuseDenseBiasAct can fuse trailing bias Add, channel-scale Mul, residual Add, and
// FusedActivation ops directly into FusedQuantizedDense without importing root-package types.
type QuantizedDenseBiasActMutator interface {
	CanFuseQuantizedDenseBias() bool
	WithFusedQuantizedDenseBias(biasIdx int) any
	CanFuseQuantizedDenseColScale() bool
	WithFusedQuantizedDenseColScale(colScaleIdx int) any
	CanFuseQuantizedDenseResidual() bool
	WithFusedQuantizedDenseResidual(residualIdx int) any
	CanFuseQuantizedDenseActivation() bool
	WithFusedQuantizedDenseActivation(cfg compute.ActivationConfig) any
}

// DotGeneralDenseInfo is implemented by cudabackend's dotGeneralParams so FuseDenseBiasAct
// can upgrade trailing-contracting MatMul DotGeneral + Bias/Scale/Residual/Activation chains
// into OpTypeFusedDense (enabling cuBLASLt Tensor Core epilogues).
type DotGeneralDenseInfo interface {
	DenseEquivalentLayout(lhsRank, rhsRank int, lhsDT, rhsDT, outDT dtypes.DType) (compute.DenseLayout, bool)
}

// Gather2DMutator is implemented by cudabackend's gatherParams so FuseGather2D can fuse
// consecutive single-axis Gather ops on adjacent axes (e.g. ONNX Resize nearest H+W gathers)
// into a single 2D gather kernel without importing root-package types.
type Gather2DMutator interface {
	SingleAxisGatherAxis(opShape, idxShape, outShape shapes.Shape) (axis int, ok bool)
	WithFusedGather2D(axis1, axis2 int) any
}

// ReduceWindowPostScaleMutator is implemented by cudabackend's reduceWindowParams so
// FuseReducePostScale can fold trailing scalar Mul/Div (e.g. Global AveragePool 1/(H*W))
// into 2D NHWC/NCHW ReduceWindow(Sum) kernels.
type ReduceWindowPostScaleMutator interface {
	CanFuseReduceWindowPostScale(inShape, outShape shapes.Shape) bool
	WithReduceWindowPostScale(scale float64) any
}

// QuantizedDenseLinear4BitInfo is implemented by cudabackend's fusedQuantizedDenseParams so
// FuseSiblingDense can group sibling packed 4-bit QuantLinear projections into a zero-copy
// multi-output launch (no weight copying or extra VRAM).
type QuantizedDenseLinear4BitInfo interface {
	Linear4BitSiblingMergeInfo() (
		wsRowBlk, wsColBlk, wsNumColBlks int,
		wzRowBlk, wzColBlk, wzNumColBlks int,
		wScaleIdx, wZPIdx, biasIdx int,
		act compute.ActivationType,
		quantizedMatmul bool,
		ok bool,
	)
}

// QuantizedDenseFP4Info is implemented by cudabackend's fusedQuantizedDenseParams so
// FuseSiblingDense can fuse sibling packed 4-bit QuantFP4 projections into zero-copy
// FusedGatedDense (gate+up+act) or FusedMultiDense (e.g. Q+K+V+Gate) launches.
type QuantizedDenseFP4Info interface {
	FP4SiblingMergeInfo() (
		packedDType dtypes.DType,
		wsRowBlk, wsColBlk, wsNumColBlks int,
		wScaleIdx, biasIdx int,
		act compute.ActivationType,
		ok bool,
	)
}

// DotGeneralAxesInfo is implemented by cudabackend's dotGeneralParams so FuseDecomposedSDPA
// can inspect batch/contracting axes and accumulator/output dtypes.
type DotGeneralAxesInfo interface {
	DotGeneralAxes() (lhsContract, lhsBatch, rhsContract, rhsBatch []int, accDT, outDT dtypes.DType)
}

// SoftmaxAxisInfo is implemented by cudabackend's fusedSoftmaxParams so FuseDecomposedSDPA
// can verify the normalized softmax axis.
type SoftmaxAxisInfo interface {
	GetSoftmaxAxis() int
}

// FusedSDPAParams holds immutable parameters for OpTypeFusedScaledDotProductAttention.
type FusedSDPAParams struct {
	NumHeads   int
	NumKVHeads int
	AxesLayout compute.AttentionAxesLayout
	Scale      float64
	Causal     bool
	HasMask    bool
	HasSeqLens bool
	HasBias    bool
}

// SliceParams holds immutable parameters for OpTypeSlice.
type SliceParams struct {
	Starts  []int
	Limits  []int
	Strides []int
}

// ReduceParams holds immutable parameters (and optional pass-fused post-scale) for OpTypeReduce*.
type ReduceParams struct {
	Axes         []int
	HasPostScale bool
	PostScale    float64
}

// ConvGeneralParams holds immutable parameters (and pass-fused epilogue flags) for OpTypeConvGeneral.
type ConvGeneralParams struct {
	Axes              compute.ConvolveAxesConfig
	Strides           []int
	Paddings          [][2]int
	InputDilations    []int
	KernelDilations   []int
	ChannelGroupCount int
	BatchGroupCount   int
	HasBias           bool
	HasResidual       bool
	Activation        compute.ActivationType
	ActivationParam   float64
	HasClamp          bool
}

// FusedActivationParams holds immutable parameters for OpTypeFusedActivation.
type FusedActivationParams struct {
	Cfg compute.ActivationConfig
}

// FusedActivationVJPParams holds immutable parameters for OpTypeFusedActivationVJP.
type FusedActivationVJPParams struct {
	Cfg  compute.ActivationConfig
	HasY bool
	HasX bool
}

// FusedDenseParams holds immutable parameters (and pass-fused epilogue flags) for OpTypeFusedDense.
// Input order is [x, w, (bias if HasBias), (colScale if HasColScale), (residual if HasResidual), (mulGate if HasMulGate)].
type FusedDenseParams struct {
	Options     compute.DenseConfig
	HasBias     bool
	HasColScale bool
	HasResidual bool
	HasMulGate  bool // equal-shaped post-activation elementwise multiply (e.g. Gemma 4 PLE gate * perLayerInput)
}

// FusedLayerNormParams holds immutable parameters (and pass-fused residual/norm modes) for OpTypeFusedLayerNorm.
type FusedLayerNormParams struct {
	Axes                []int
	Epsilon             float64
	HasGamma            bool
	HasGammaScale       bool // optional extra channel scale pre-multiplied with gamma (e.g. Dory2.0 AdaLN)
	HasBeta             bool
	IsRMSNorm           bool
	IsL2Norm            bool    // when true, omits 1/N mean factor: x * rsqrt(sum(x^2) + eps)
	HasOutputScale      bool    // when true (and !HasGamma), scales normalized output by OutputScale
	OutputScale         float64 // scalar output scale when HasOutputScale is true
	GammaOffset         float64
	ResidualMode        uint32  // LayerNormResidualNone, Pre, Post, PreWriteSum, PostSiLUGate, PostNorm, or PostNormWriteSum; residual/gate is last input (before optional resScale) when != 0
	ResidualSumOutID    int     // node ID receiving the residual sum when IsLayerNormWriteSum(ResidualMode)
	PostNormEpsilon     float64 // epsilon for the inner (first) RMSNorm in PostNorm / PostNormWriteSum
	PostNormGammaOffset float64 // gamma offset for the inner (first) RMSNorm in PostNorm / PostNormWriteSum
	HasPostNormGamma    bool    // whether the inner (first) RMSNorm has a gamma weight (placed right before residual)
	HasResScale         bool    // optional scalar multiplier applied to (post_norm(x) + residual) before sum_out and outer RMSNorm (e.g. Gemma 4 layer_scalar)
	NumGroups           int     // group count for LayerNormResidualPreSiLUGateGroup (Dory2.0 GDP RMSNormGatedGroup)
}

// Axis0ScalarGatherProvider is implemented by gather parameter structs that can check
// whether a Gather node performs a scalar axis-0 slice extraction (e.g. historyState[commitIdx]).
type Axis0ScalarGatherProvider interface {
	IsAxis0ScalarGather(opShape, idxShape, outShape shapes.Shape) bool
}

// FusedLinearAttentionParams holds immutable parameters for OpTypeFusedLinearAttention.
type FusedLinearAttentionParams struct {
	AxesLayout         compute.AttentionAxesLayout
	LogDecayIdx        int
	BetaIdx            int
	InitStateIdx       int
	ChannelDecay       bool
	UseQKL2Norm        bool
	QueryScale         float64
	TiledKVHeads       bool
	ReturnFinalState   bool
	QuantizedMatmuls   bool
	CompactQSteps      int  // >1: q input is compact [B, S/m, ...] (BSHD), active only on sub-step m-1
	CompactGSteps      int  // >1: logDecay input is compact [B, S/m, ...] (BSHD), active only on sub-step 0
	InitStateCommitIdx int  // index into node.Inputs of scalar commitIdx when InitHistSlots > 0
	InitHistSlots      int  // >0: InitStateIdx points to 5D history [H, B, Hv, Dk, Dv] indexed by InitStateCommitIdx
	BetaApplySigmoid   bool // if true, beta input holds raw pre-sigmoid logits
	GModeSoftplus      bool // if true, g input holds raw a_proj; computes scale[h] * softplus(a + bias[h])
	GBiasIdx           int  // index into node.Inputs of per-V-head bias [Hv] when GModeSoftplus
	GScaleIdx          int  // index into node.Inputs of per-V-head scale [Hv] when GModeSoftplus
	HasOutHistWrite    bool // if true, finalState writes directly into InitState history buffer at OutHistWriteIdx
	OutHistNodeID      int  // absorbed downstream DynamicUpdateSlice node ID when HasOutHistWrite
	OutHistWriteIdx    int  // index into node.Inputs of scalar writeSlot when HasOutHistWrite
}

// Node is the driver-free SSA IR node view operated on by compile-time passes.
type Node struct {
	ID              int
	OpType          compute.OpType
	Shape           shapes.Shape
	Inputs          []*Node
	ClosureCaptures [][]*Node
	IsCaptured      bool
	IsMultiOutput   bool
	HoistAsWeight   bool
	ParentNode      *Node
	OutputIdx       int
	// ConstBytes holds the host constant payload only when backed by host bytes
	// (nil for pre-uploaded GPU constBufs and cross-builder shared constants).
	ConstBytes []byte
	Data       any
}

// Graph is the driver-free SSA function view passed to registered compilation passes.
type Graph struct {
	Nodes   []*Node
	Params  []*Node
	Outputs []*Node
}

// State holds mutable compilation state and fusion metadata shared across registered passes.
type State struct {
	Live                []bool
	IsOutput            []bool
	FusedActMul         map[int]compute.ActivationType
	FusedGatedDense     map[int]FusedGatedDenseSpec
	FusedMultiDense     map[int]FusedMultiDenseSpec
	MultiDenseSkipped   map[int]int // skipped member node ID -> lead node ID
	FusedElemVM         map[int]FusedElemVMSpec
	FusedMultiElemVM    map[int]FusedMultiElemVMSpec
	FusedElemVMReduce   map[int]FusedElemVMReduceSpec
	ElemVMSkipped       map[int]int // skipped member/reduce node ID -> lead node ID
	FusedMultiSlice     map[int]FusedMultiSliceSpec
	MultiSliceSkipped   map[int]int // skipped member node ID -> lead node ID
	FusedDUSChain       map[int]FusedDUSChainSpec
	FusedQKVPrep        map[int]FusedQKVPrepSpec
	QKVPrepSkipped      map[int]int // skipped member node ID -> lead node ID
	FusedConv1DStep       map[int]FusedConv1DStepSpec
	Conv1DStepSkipped     map[int]int // skipped newConvState Slice node ID -> lead node ID
	FusedLinearAttnHist   map[int]FusedLinearAttnHistSpec
	LinearAttnHistSkipped map[int]int // skipped secondary output node ID -> lead node ID
	LayerNormSumSkipped   map[int]int // skipped multi-consumer Add node ID -> FusedLayerNorm lead node ID
}

// CountUses counts live consumers of each node (including closure captures and function outputs).
func (s *State) CountUses(g *Graph) []int {
	useCount := make([]int, len(g.Nodes))
	for step, node := range g.Nodes {
		if !s.Live[step] {
			continue
		}
		for _, in := range node.Inputs {
			useCount[in.ID]++
		}
		for _, capList := range node.ClosureCaptures {
			for _, capNode := range capList {
				useCount[capNode.ID]++
			}
		}
	}
	for id, out := range s.IsOutput {
		if out {
			useCount[id]++
		}
	}
	return useCount
}

// PruneDead recalculates reachability from outputs and parameters so any nodes orphaned
// by an optimization pass are marked dead before subsequent passes run.
func (s *State) PruneDead(g *Graph) {
	newLive := make([]bool, len(g.Nodes))
	queue := make([]int, 0, len(g.Outputs)+len(g.Params))
	mark := func(id int) {
		if id >= 0 && id < len(newLive) && !newLive[id] {
			newLive[id] = true
			queue = append(queue, id)
		}
	}
	for _, out := range g.Outputs {
		mark(out.ID)
	}
	for _, p := range g.Params {
		mark(p.ID)
	}
	for len(queue) > 0 {
		id := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		node := g.Nodes[id]
		if node.ParentNode != nil {
			mark(node.ParentNode.ID)
		}
		if leadID, ok := s.MultiDenseSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := s.ElemVMSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := s.MultiSliceSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := s.QKVPrepSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := s.Conv1DStepSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := s.LinearAttnHistSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := s.LayerNormSumSkipped[id]; ok {
			mark(leadID)
		}
		for _, in := range node.Inputs {
			mark(in.ID)
		}
		for _, capList := range node.ClosureCaptures {
			for _, capNode := range capList {
				mark(capNode.ID)
			}
		}
	}
	s.Live = newLive
}

// Pass is a compile-time IR pattern-matching / optimization pass registered via Register
// and executed in descending priority order during compilation.
type Pass interface {
	Name() string
	Apply(g *Graph, state *State) (modified bool)
}

type priorityPass struct {
	priority int
	pass     Pass
}

var registeredPasses []priorityPass

// Register registers a compile-time IR optimization pass. Higher priority runs first.
// Must only be called from init().
func Register(priority int, pass Pass) {
	registeredPasses = append(registeredPasses, priorityPass{priority: priority, pass: pass})
	slices.SortFunc(registeredPasses, func(a, b priorityPass) int {
		if a.priority > b.priority {
			return -1
		}
		if a.priority < b.priority {
			return 1
		}
		return 0
	})
}

// Run executes all registered passes in descending priority order, pruning dead nodes
// after each modifying pass.
func Run(g *Graph, state *State) {
	for _, entry := range registeredPasses {
		if entry.pass.Apply(g, state) {
			state.PruneDead(g)
		}
	}
}

// IsFusedFloatDType reports whether dt is a float dtype supported by fused CUDA kernels
// (Float32, Float64, Float16, BFloat16).
func IsFusedFloatDType(dt dtypes.DType) bool {
	switch dt {
	case dtypes.Float32, dtypes.Float64, dtypes.Float16, dtypes.BFloat16:
		return true
	default:
		return false
	}
}

// IsUnaryElementwiseOp reports whether op is a standard unary elementwise/predicate op.
func IsUnaryElementwiseOp(op compute.OpType) bool {
	if _, ok := ptx.UnaryOpCode(op); ok {
		return true
	}
	if _, ok := ptx.PredOpCode(op); ok {
		return true
	}
	return op == compute.OpTypeReal || op == compute.OpTypeImag
}

// IsBinaryElementwiseOp reports whether op is a standard binary elementwise/comparison op.
func IsBinaryElementwiseOp(op compute.OpType) bool {
	if _, ok := ptx.BinaryOpCode(op); ok {
		return true
	}
	if _, ok := ptx.CmpOpCode(op); ok {
		return true
	}
	return op == compute.OpTypeComplex
}

// IsReduceOp reports whether op is one of the 10 standard Reduce* operations.
func IsReduceOp(op compute.OpType) bool {
	switch op {
	case compute.OpTypeReduceSum,
		compute.OpTypeReduceProduct,
		compute.OpTypeReduceMax,
		compute.OpTypeReduceMin,
		compute.OpTypeReduceBitwiseAnd,
		compute.OpTypeReduceBitwiseOr,
		compute.OpTypeReduceBitwiseXor,
		compute.OpTypeReduceLogicalAnd,
		compute.OpTypeReduceLogicalOr,
		compute.OpTypeReduceLogicalXor:
		return true
	default:
		return false
	}
}

// ReduceOpCode maps a standard Reduce* OpType to its ptx.ReduceOp* code.
func ReduceOpCode(op compute.OpType) (uint32, bool) {
	switch op {
	case compute.OpTypeReduceSum:
		return ptx.ReduceOpSum, true
	case compute.OpTypeReduceProduct:
		return ptx.ReduceOpProd, true
	case compute.OpTypeReduceMax:
		return ptx.ReduceOpMax, true
	case compute.OpTypeReduceMin:
		return ptx.ReduceOpMin, true
	case compute.OpTypeReduceBitwiseAnd:
		return ptx.ReduceOpBitAnd, true
	case compute.OpTypeReduceBitwiseOr:
		return ptx.ReduceOpBitOr, true
	case compute.OpTypeReduceBitwiseXor:
		return ptx.ReduceOpBitXor, true
	case compute.OpTypeReduceLogicalAnd:
		return ptx.ReduceOpLogAnd, true
	case compute.OpTypeReduceLogicalOr:
		return ptx.ReduceOpLogOr, true
	case compute.OpTypeReduceLogicalXor:
		return ptx.ReduceOpLogXor, true
	default:
		return 0, false
	}
}

// IsPureConstExprOp reports whether op is a deterministic, side-effect-free,
// single-output operation eligible for compile-time constant-expression hoisting.
func IsPureConstExprOp(op compute.OpType) bool {
	if IsUnaryElementwiseOp(op) || IsBinaryElementwiseOp(op) {
		return true
	}
	switch op {
	case compute.OpTypeConstant,
		compute.OpTypeIota,
		compute.OpTypeConvertDType,
		compute.OpTypeBitcast,
		compute.OpTypeReshape,
		compute.OpTypeIdentity,
		compute.OpTypeTranspose,
		compute.OpTypeBroadcastInDim,
		compute.OpTypeSlice,
		compute.OpTypeConcatenate,
		compute.OpTypePad,
		compute.OpTypeReverse,
		compute.OpTypeWhere,
		compute.OpTypeClamp,
		compute.OpTypeGather,
		compute.OpTypeReduceSum,
		compute.OpTypeReduceProduct,
		compute.OpTypeReduceMax,
		compute.OpTypeReduceMin,
		compute.OpTypeReduceBitwiseAnd,
		compute.OpTypeReduceBitwiseOr,
		compute.OpTypeReduceBitwiseXor,
		compute.OpTypeReduceLogicalAnd,
		compute.OpTypeReduceLogicalOr,
		compute.OpTypeReduceLogicalXor,
		compute.OpTypeArgMinMax,
		compute.OpTypeCumSum,
		compute.OpTypeCumMax,
		compute.OpTypeDotGeneral,
		compute.OpTypeFusedDense,
		compute.OpTypeFusedQuantizedDense,
		compute.OpTypeFusedActivation,
		compute.OpTypeFusedSoftmax,
		compute.OpTypeFusedLayerNorm,
		compute.OpTypeFusedRoPE:
		return true
	}
	return false
}

// ShapesMatchForBinaryFusion reports whether two operands of a binary op (Add/Mul) have
// compatible non-broadcast shapes for fusion: identical rank, dtype, static dimensions,
// and matching dynamic axes (never pairing a dynamic dimension with a static broadcast dim like 1).
func ShapesMatchForBinaryFusion(a, b shapes.Shape) bool {
	if a.DType != b.DType || a.Rank() != b.Rank() {
		return false
	}
	for i, da := range a.Dimensions {
		db := b.Dimensions[i]
		if da != db {
			return false
		}
		if da == shapes.DynamicDim {
			na, nb := a.AxisName(i), b.AxisName(i)
			if na != "" && nb != "" && na != nb {
				return false
			}
		}
	}
	return true
}

// ContiguousSliceByteOffset checks whether slicing inShape with (starts, limits, strides) produces
// a single contiguous sub-block of inShape's row-major memory. If so, returns the starting byte offset.
func ContiguousSliceByteOffset(inShape, outShape shapes.Shape, starts, limits, strides []int) (uintptr, bool) {
	if outShape.IsZeroSize() || inShape.Rank() == 0 {
		return 0, false
	}
	rank := inShape.Rank()
	inDims := inShape.Dimensions
	outDims := outShape.Dimensions
	for d := range rank {
		if outDims[d] > 1 && strides[d] != 1 {
			return 0, false
		}
	}
	// Walk from innermost to outermost axis:
	// - Full axes (starts[d]==0 && limits[d]==inDims[d]) stay contiguous.
	// - At the first non-full axis d, any contiguous sub-range [starts[d]:limits[d]] is contiguous
	//   as long as every outer axis k < d has outDims[k] == 1.
	seenNonFull := false
	for d := rank - 1; d >= 0; d-- {
		if !seenNonFull {
			if starts[d] != 0 || limits[d] != inDims[d] {
				seenNonFull = true
			}
		} else {
			if outDims[d] != 1 {
				return 0, false
			}
		}
	}
	elemOff := uint64(0)
	stride := uint64(1)
	for d := rank - 1; d >= 0; d-- {
		elemOff += uint64(starts[d]) * stride
		stride *= uint64(inDims[d])
	}
	return uintptr(elemOff) * uintptr(inShape.DType.Size()), true
}

// ComputeConstExprMask marks pure parameter-independent static-shape subgraphs eligible
// for compile-time constant hoisting so later passes avoid pulling them into runtime kernels.
func ComputeConstExprMask(g *Graph, state *State) []bool {
	isConstExpr := make([]bool, len(g.Nodes))
	for step, node := range g.Nodes {
		if !state.Live[step] || node.ParentNode != nil || node.IsCaptured || node.IsMultiOutput {
			continue
		}
		if node.OpType == compute.OpTypeConstant {
			isConstExpr[step] = true
			continue
		}
		if node.Shape.IsDynamic() || !IsPureConstExprOp(node.OpType) {
			continue
		}
		if _, ok := state.FusedGatedDense[step]; ok {
			continue
		}
		if _, ok := state.FusedMultiDense[step]; ok {
			continue
		}
		if _, ok := state.MultiDenseSkipped[step]; ok {
			continue
		}
		if _, ok := state.FusedElemVM[step]; ok {
			continue
		}
		if _, ok := state.FusedMultiElemVM[step]; ok {
			continue
		}
		if _, ok := state.FusedElemVMReduce[step]; ok {
			continue
		}
		if _, ok := state.ElemVMSkipped[step]; ok {
			continue
		}
		if _, ok := state.FusedMultiSlice[step]; ok {
			continue
		}
		if _, ok := state.MultiSliceSkipped[step]; ok {
			continue
		}
		if _, ok := state.FusedDUSChain[step]; ok {
			continue
		}
		if _, ok := state.FusedQKVPrep[step]; ok {
			continue
		}
		if _, ok := state.QKVPrepSkipped[step]; ok {
			continue
		}
		if _, ok := state.FusedConv1DStep[step]; ok {
			continue
		}
		if _, ok := state.Conv1DStepSkipped[step]; ok {
			continue
		}
		if _, ok := state.FusedLinearAttnHist[step]; ok {
			continue
		}
		if _, ok := state.LinearAttnHistSkipped[step]; ok {
			continue
		}
		if _, ok := state.LayerNormSumSkipped[step]; ok {
			continue
		}
		if node.OpType == compute.OpTypeFusedLayerNorm {
			if p, ok := node.Data.(FusedLayerNormParams); ok && IsLayerNormWriteSum(p.ResidualMode) {
				continue
			}
		}
		maxSingle := int64(MaxHoistSingleTensorBytes)
		if node.HoistAsWeight || IsCompactWeightPreprocOp(node.OpType, node.Shape.DType) {
			maxSingle = MaxHoistWeightSingleTensorBytes
		}
		if node.Shape.ByteSize() > maxSingle {
			continue
		}
		allConst := true
		for _, in := range node.Inputs {
			if !isConstExpr[in.ID] {
				allConst = false
				break
			}
		}
		if allConst {
			isConstExpr[step] = true
		}
	}
	return isConstExpr
}
