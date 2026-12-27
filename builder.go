// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"
	"slices"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/passes"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/notimplemented"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/sets"
	"github.com/pkg/errors"
)

type dynamicAxisSource struct {
	node *irNode
	axis int
}

// irNode represents a single SSA operation recorded during graph building.
type irNode struct {
	id              int
	fn              *Function
	opType          compute.OpType
	shape           shapes.Shape
	inputs          []*irNode
	closureCaptures [][]*irNode // per-closure captured parent nodes (for If, While, Sort)
	paramIdx        int
	paramName       string
	isCaptured      bool
	captureIdx      int
	constBytes      []byte           // host copy of constant payload (uploaded once at Compile)
	constBuf        *Buffer          // pre-uploaded GPU buffer (e.g., from ConstantFromBuffer)
	sharedConst     *sharedConstData // cross-builder shared constant storage
	data            any              // op-specific immutable parameter struct
	isMultiOutput   bool             // true for parent node producing multiple outputs
	multiOutputs    []*irNode        // projection nodes referencing this parent node
	parentNode      *irNode                  // non-nil for projection nodes of a multi-output op
	outputIdx       int                      // output index within parentNode.multiOutputs
	hoistAsWeight   bool                     // pure const-expr weight preprocessing eligible up to 16 MiB hoisting
	annotations     []profile.NodeAnnotation // Builder annotations attached at node creation & preserved across fusions
}

// compiledFunc holds compiled execution metadata and VRAM constants for one Function or closure.
const (
	q8EmitNone uint8 = 0
	q8EmitQ8_1 uint8 = 1 // M == 1 SoA Q8_1 (32-elem blocks: qs + float2 ds)
	q8EmitQ8_K uint8 = 2 // M >= 2 SoA Q8_K (256-elem superblocks: qs + float d + uint4 bsums)
)

func q8BufferBytes(mode uint8, totalElems uint64) uint64 {
	if mode == q8EmitQ8_K {
		dOff := (totalElems + 15) &^ 15
		totalSB := totalElems / 256
		bsumsOff := (dOff + totalSB*4 + 15) &^ 15
		return bsumsOff + totalSB*16
	}
	return ((totalElems + 15) &^ 15) + (totalElems/32)*8
}

type compiledFunc struct {
	fn                  *Function
	name                string
	nodes               []*irNode
	constBufs           map[int]*Buffer
	inputNames          []string
	inputShapes         []shapes.Shape
	outputIDs           []int
	outputShapes        []shapes.Shape
	lastUse             []int
	isOutput            []bool
	nodeHasDynamic      []bool
	live                []bool
	hostOnly            []bool
	fusedActMul         map[int]compute.ActivationType
	fusedGatedDense     map[int]fusedGatedDenseSpec
	fusedMultiDense     map[int]fusedMultiDenseSpec
	multiDenseSkipped   map[int]int
	fusedElemVM         map[int]fusedElemVMSpec
	fusedMultiElemVM    map[int]fusedMultiElemVMSpec
	fusedElemVMReduce   map[int]fusedElemVMReduceSpec
	elemVMSkipped       map[int]int
	fusedMultiSlice     map[int]fusedMultiSliceSpec
	multiSliceSkipped   map[int]int
	fusedDUSChain       map[int]fusedDUSChainSpec
	fusedQKVPrep        map[int]fusedQKVPrepSpec
	qkvPrepSkipped      map[int]int
	fusedConv1DStep       map[int]fusedConv1DStepSpec
	conv1DStepSkipped     map[int]int
	fusedLinearAttnHist   map[int]fusedLinearAttnHistSpec
	linearAttnHistSkipped map[int]int
	layerNormSumSkipped   map[int]int
	mergedWeights       map[int]*Buffer
	scaledDenseWeights  map[int]*Buffer
	scaledDenseBias     map[int]*Buffer
	scaledNormGamma     map[int]*Buffer
	quantColScaleSafe   map[int]bool
	cachedWeightNodes   []int
	constHoisted        []bool
	lnEmitQ8SoA         []uint8 // 0=none, 1=Q8_1 (M==1), 2=Q8_K (M>=2) fused producer epilogue
	q8RootID            []int  // maps Reshape/DynamicReshape views back to underlying producer node ID for q8QuantCache lookup
	lnQ8LastUse         []int  // last step reading q8QuantCache[rootID] (0 if none)

	// Compile-time CUDA Graph capture metadata.
	graphCapturable  bool
	hasDynamicShapes bool
	usesCuBLAS       bool
	usesCuDNN        bool
	neededPTXModules []string

	// Compile-time pre-control-flow prefix CUDA Graph capture metadata (used when
	// graphCapturable is false due to a trailing While/If/etc., e.g. encoder-decoder models).
	prefixSplitStep      int
	prefixCF             *compiledFunc
	prefixHostOutIDs     []int
	prefixHostEvalFailed bool

	// Compile-time host-side shape & scalar-output evaluator plan for closure/prefix CUDA Graph capture.
	hasDynDimSpecOps bool
	hostEvalSteps    []int
	hostEvalOutputs  []bool
}

// Builder implements compute.Builder for the CUDA backend.
type Builder struct {
	notimplemented.Builder

	backend   *Backend
	name      string
	mainFn    *Function
	functions []*Function
	errFn           func(compute.OpType) error
	compiled        bool
	annotationStack []any
}

// PushAnnotation implements compute.Builder.
func (b *Builder) PushAnnotation(annotation any) error {
	if b.backend.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "backend %q: PushAnnotation(%q)", BackendName, b.name)
	}
	if b.compiled {
		return errors.Errorf("backend %q: builder %q already compiled", BackendName, b.name)
	}
	b.annotationStack = append(b.annotationStack, annotation)
	return nil
}

// PopAnnotation implements compute.Builder.
func (b *Builder) PopAnnotation() error {
	if b.backend.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "backend %q: PopAnnotation(%q)", BackendName, b.name)
	}
	if len(b.annotationStack) == 0 {
		return errors.Errorf("backend %q: PopAnnotation(%q): annotation stack is empty", BackendName, b.name)
	}
	b.annotationStack[len(b.annotationStack)-1] = nil
	b.annotationStack = b.annotationStack[:len(b.annotationStack)-1]
	return nil
}

// CurrentAnnotation implements compute.Builder.
func (b *Builder) CurrentAnnotation() any {
	if b == nil || len(b.annotationStack) == 0 {
		return nil
	}
	return b.annotationStack[len(b.annotationStack)-1]
}

var _ compute.Builder = (*Builder)(nil)

func newBuilder(b *Backend, name string) *Builder {
	errFn := func(op compute.OpType) error {
		if b.IsFinalized() {
			return errors.Wrapf(compute.ErrBackendFinalized, "backend %q: builder %q op %s", BackendName, name, op)
		}
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: op %s not yet implemented", BackendName, op)
	}
	builder := &Builder{
		Builder: notimplemented.Builder{ErrFn: errFn},
		backend: b,
		name:    name,
		errFn:   errFn,
	}
	builder.mainFn = newFunction(builder, compute.MainName, nil, errFn)
	builder.functions = []*Function{builder.mainFn}
	return builder
}

// Name returns the computation name.
func (b *Builder) Name() string {
	return b.name
}

// Main returns the main function of this computation.
func (b *Builder) Main() compute.Function {
	return b.mainFn
}

// NewFunction creates a new named function within this builder.
func (b *Builder) NewFunction(name string) (compute.Function, error) {
	if b.backend.IsFinalized() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: NewFunction(%q)", BackendName, name)
	}
	if b.compiled {
		return nil, errors.Errorf("backend %q: builder %q already compiled", BackendName, b.name)
	}
	if name == "" || name == compute.MainName {
		return nil, errors.Errorf("backend %q: NewFunction invalid name %q", BackendName, name)
	}
	for _, fn := range b.functions {
		if fn.name == name {
			return nil, errors.Errorf("backend %q: function %q already exists in builder %q", BackendName, name, b.name)
		}
	}
	fn := newFunction(b, name, nil, b.errFn)
	b.functions = append(b.functions, fn)
	return fn, nil
}

// OpShape returns the shape of a computation value belonging to any function in this builder,
// or a shared constant created on the same backend.
func (b *Builder) OpShape(op compute.Value) (shapes.Shape, error) {
	if b.backend.IsFinalized() {
		return shapes.Invalid(), errors.Wrapf(compute.ErrBackendFinalized, "backend %q: OpShape", BackendName)
	}
	n, ok := op.(*irNode)
	if !ok || n == nil || n.fn == nil {
		return shapes.Invalid(), errors.Errorf("backend %q: OpShape: invalid value %T", BackendName, op)
	}
	if n.fn.builder != b {
		if n.opType == compute.OpTypeConstant && n.sharedConst != nil && n.sharedConst.backend == b.backend {
			return n.shape.Clone(), nil
		}
		return shapes.Invalid(), errors.Errorf("backend %q: OpShape: invalid value %T", BackendName, op)
	}
	return n.shape.Clone(), nil
}

// elimIdentityNodes rewires consumers of no-op OpTypeIdentity nodes directly to their
// underlying inputs and kills non-escaping Identity nodes before layout and fusion passes.
func elimIdentityNodes(fn *Function, live, isOutput []bool) {
	n := len(fn.nodes)
	if n == 0 {
		return
	}
	captured := make([]bool, n)
	for id, node := range fn.nodes {
		if !live[id] {
			continue
		}
		if node.isCaptured {
			captured[id] = true
		}
		for _, capList := range node.closureCaptures {
			for _, cn := range capList {
				captured[cn.id] = true
			}
		}
	}
	alias := make([]*irNode, n)
	for i, node := range fn.nodes {
		alias[i] = node
	}
	for id, node := range fn.nodes {
		if !live[id] {
			continue
		}
		for j, in := range node.inputs {
			if target := alias[in.id]; target != in {
				node.inputs[j] = target
			}
		}
		if node.opType == compute.OpTypeIdentity && len(node.inputs) == 1 &&
			!captured[id] && node.parentNode == nil && !node.isMultiOutput {
			alias[id] = node.inputs[0]
			if !isOutput[id] {
				live[id] = false
			}
		}
	}
}

func (b *Builder) compileFunctionLocked(fn *Function, deviceNum compute.DeviceNum) (*compiledFunc, error) {
	inputNames := make([]string, len(fn.params))
	inputShapes := make([]shapes.Shape, len(fn.params))
	for i, p := range fn.params {
		inputNames[i] = p.paramName
		inputShapes[i] = p.shape.Clone()
	}

	outputIDs := make([]int, len(fn.outputs))
	outputShapes := make([]shapes.Shape, len(fn.outputs))
	for i, out := range fn.outputs {
		outputIDs[i] = out.id
		outputShapes[i] = out.shape.Clone()
	}

	// Dead-code elimination (DCE): walk backwards from function outputs (and keep all parameters)
	// so unreachable ops (e.g., unused decomposed graphs built alongside FusedOps for VJP) are
	// neither uploaded as constants nor executed on the GPU.
	live := make([]bool, len(fn.nodes))
	queue := make([]int, 0, len(outputIDs))
	markLive := func(id int) {
		if id >= 0 && id < len(live) && !live[id] {
			live[id] = true
			queue = append(queue, id)
		}
	}
	for _, outID := range outputIDs {
		markLive(outID)
	}
	for _, p := range fn.params {
		markLive(p.id)
	}
	for len(queue) > 0 {
		id := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		node := fn.nodes[id]
		if node.parentNode != nil {
			markLive(node.parentNode.id)
		}
		for _, in := range node.inputs {
			markLive(in.id)
		}
		for _, capList := range node.closureCaptures {
			for _, capNode := range capList {
				markLive(capNode.id)
			}
		}
	}

	isOutput := make([]bool, len(fn.nodes))
	for _, outID := range outputIDs {
		isOutput[outID] = true
	}

	// Fold zero-copy Reshape/Bitcast chains over static Constants directly into aliased
	// OpTypeConstant nodes before running fusion passes. This eliminates runtime Reshape/Bitcast
	// overhead on packed sub-byte weights (e.g., Uint8 -> Uint4 MatMulNBits constants) with zero
	// extra VRAM and exposes them as Constants to FuseSiblingDense.
	{
		constUseCount := make([]int, len(fn.nodes))
		for id, n := range fn.nodes {
			if !live[id] {
				continue
			}
			for _, in := range n.inputs {
				constUseCount[in.id]++
			}
			for _, capList := range n.closureCaptures {
				for _, cn := range capList {
					constUseCount[cn.id]++
				}
			}
		}
		foldedAny := false
		for _, node := range fn.nodes {
			if !live[node.id] || isOutput[node.id] || len(node.inputs) != 1 || node.shape.IsDynamic() {
				continue
			}
			if node.opType != compute.OpTypeReshape && node.opType != compute.OpTypeBitcast {
				continue
			}
			in := node.inputs[0]
			if in.opType != compute.OpTypeConstant || in.shape.IsDynamic() || in.shape.ByteSize() != node.shape.ByteSize() {
				continue
			}
			switch {
			case in.sharedConst != nil:
				node.opType = compute.OpTypeConstant
				node.sharedConst = in.sharedConst
				node.inputs = nil
				node.data = nil
				foldedAny = true
			case in.constBuf != nil:
				aliased, aErr := in.constBuf.aliasWithShapeLocked(node.shape)
				if aErr == nil {
					if !in.shape.Equal(node.shape) {
						aliased.hasHostScalarInt = false
						aliased.hasHostScalarBool = false
						aliased.hostIntVec = nil
					}
					node.opType = compute.OpTypeConstant
					node.constBuf = aliased
					node.inputs = nil
					node.data = nil
					foldedAny = true
				}
			case in.constBytes != nil && constUseCount[in.id] == 1 && !isOutput[in.id]:
				node.opType = compute.OpTypeConstant
				node.constBytes = in.constBytes
				in.constBytes = nil
				node.inputs = nil
				node.data = nil
				foldedAny = true
			}
		}
		if foldedAny {
			// Re-run DCE so folded source constants with no remaining consumers aren't uploaded.
			clear(live)
			queue = queue[:0]
			for _, outID := range outputIDs {
				markLive(outID)
			}
			for _, p := range fn.params {
				markLive(p.id)
			}
			for len(queue) > 0 {
				id := queue[len(queue)-1]
				queue = queue[:len(queue)-1]
				node := fn.nodes[id]
				if node.parentNode != nil {
					markLive(node.parentNode.id)
				}
				for _, in := range node.inputs {
					markLive(in.id)
				}
				for _, capList := range node.closureCaptures {
					for _, capNode := range capList {
						markLive(capNode.id)
					}
				}
			}
		}
	}

	// Eliminate stray no-op Identity nodes before layout conversion and fusion passes
	// so ONNX/Paddle Identity ops never block Conv/Dense/LayerNorm epilogue fusion.
	elimIdentityNodes(fn, live, isOutput)

	// Convert float 2D NCHW vision trunks to NHWC layout before downstream fusion passes.
	convertNCHWToNHWCPass(fn, &live, &isOutput, outputIDs)

	// Fold constant channel-affine / BatchNorm chains into ConvGeneral weights + bias so
	// FuseConvBiasAct can absorb Conv + BN + Activation into a single op and hoistConstExprsLocked
	// precomputes the folded weights once at Compile() time.
	foldConvAffinePass(fn, &live, &isOutput, outputIDs)

	// Run registered compile-time IR pattern-matching / fusion passes in priority order.
	optState := &passes.State{
		Live:     live,
		IsOutput: isOutput,
	}
	runGraphPasses(fn, optState)
	live = optState.Live
	fusedActMul := optState.FusedActMul

	// Compute last-use index for each live node (including closure captures) so intermediate VRAM
	// can be freed eagerly during execution.
	lastUse := make([]int, len(fn.nodes))
	for i := range lastUse {
		lastUse[i] = -1
	}
	nodeHasDynamic := make([]bool, len(fn.nodes))
	for step, node := range fn.nodes {
		if !live[step] {
			continue
		}
		hasDyn := node.shape.IsDynamic()
		for _, in := range node.inputs {
			if step > lastUse[in.id] {
				lastUse[in.id] = step
			}
			if in.shape.IsDynamic() || nodeHasDynamic[in.id] {
				hasDyn = true
			}
		}
		for _, capList := range node.closureCaptures {
			for _, capNode := range capList {
				if step > lastUse[capNode.id] {
					lastUse[capNode.id] = step
				}
			}
		}
		nodeHasDynamic[step] = hasDyn
	}
	for _, outID := range outputIDs {
		lastUse[outID] = len(fn.nodes)
	}

	// Identify DynamicDimensionSize / DynamicShape nodes (and small integer shape vectors,
	// scalar integer arithmetic/comparisons, Where, Reshape, Slice, Concatenate, ConvertDType
	// derived purely from them and host-cached constants) whose values are exclusively consumed
	// on the host as dynamic dimension spec arguments (DynamicReshape, DynamicBroadcastInDim,
	// DynamicIota, DynamicPad, RNGBitGenerator) and never escape as outputs or closure captures.
	// Such nodes skip VRAM allocation and GPU kernel launches completely and avoid mid-graph
	// host-sync stalls so dynamic-shape graphs stay CUDA-Graph capturable.
	isHostScalarConst := func(n *irNode) bool {
		if n.opType != compute.OpTypeConstant || n.shape.IsDynamic() || n.shape.Size() != 1 || n.shape.Rank() > 1 || !n.shape.DType.IsInt() {
			return false
		}
		if len(n.constBytes) >= n.shape.DType.Size() {
			return true
		}
		if n.sharedConst != nil && (len(n.sharedConst.hostScalarBytes()) >= n.shape.DType.Size() || len(n.sharedConst.hostIntVec) == 1) {
			return true
		}
		return n.constBuf != nil && n.constBuf.hasHostScalarInt
	}
	isHostIntVecConst := func(n *irNode) bool {
		if n.opType != compute.OpTypeConstant || n.shape.Rank() != 1 || n.shape.IsDynamic() ||
			!n.shape.DType.IsInt() || n.shape.Size() <= 0 || n.shape.Size() > maxHostIntVecLen {
			return false
		}
		if len(n.constBytes) >= n.shape.Size()*n.shape.DType.Size() {
			return true
		}
		if n.sharedConst != nil && len(n.sharedConst.hostIntVec) == n.shape.Size() {
			return true
		}
		return n.constBuf != nil && len(n.constBuf.hostIntVec) == n.shape.Size()
	}
	isHostBoolConst := func(n *irNode) bool {
		if n.opType != compute.OpTypeConstant || n.shape.IsDynamic() || n.shape.Size() != 1 || n.shape.Rank() > 1 || n.shape.DType != dtypes.Bool {
			return false
		}
		if len(n.constBytes) >= 1 {
			return true
		}
		if n.sharedConst != nil && n.sharedConst.hasScalarBool {
			return true
		}
		return n.constBuf != nil && n.constBuf.hasHostScalarBool
	}
	isHostFloatConst := func(n *irNode) bool {
		if n.opType != compute.OpTypeConstant || n.shape.IsDynamic() || n.shape.Size() != 1 || n.shape.Rank() > 1 ||
			(n.shape.DType != dtypes.Float32 && n.shape.DType != dtypes.Float64) {
			return false
		}
		if len(n.constBytes) >= n.shape.DType.Size() {
			return true
		}
		if n.sharedConst != nil && n.sharedConst.hasScalarFloat {
			return true
		}
		return n.constBuf != nil && n.constBuf.hasHostScalarFloat
	}
	hostOnly := make([]bool, len(fn.nodes))
	for id, node := range fn.nodes {
		if !live[id] || isOutput[id] {
			continue
		}
		if node.opType == compute.OpTypeDynamicDimensionSize {
			hostOnly[id] = true
			continue
		}
		if node.opType == compute.OpTypeDynamicShape && node.shape.Rank() == 1 &&
			!node.shape.IsDynamic() && node.shape.Size() <= maxHostIntVecLen {
			hostOnly[id] = true
			continue
		}
		if node.opType == compute.OpTypeSlice && len(node.inputs) == 1 &&
			node.shape.Rank() == 1 && !node.shape.IsDynamic() && node.shape.Size() <= maxHostIntVecLen &&
			node.shape.DType.IsInt() && hostOnly[node.inputs[0].id] {
			hostOnly[id] = true
			continue
		}
		if node.opType == compute.OpTypeGather && len(node.inputs) == 2 &&
			!node.shape.IsDynamic() && node.shape.Rank() <= 1 && node.shape.Size() > 0 && node.shape.Size() <= maxHostIntVecLen &&
			node.shape.DType.IsInt() && hostOnly[node.inputs[0].id] && node.inputs[0].shape.Rank() == 1 &&
			(hostOnly[node.inputs[1].id] || isHostScalarConst(node.inputs[1]) || isHostIntVecConst(node.inputs[1])) {
			if gp, okGP := node.data.(gatherParams); okGP && !gp.fused2D &&
				len(gp.startIndexMap) == 1 && gp.startIndexMap[0] == 0 && len(gp.sliceSizes) == 1 && gp.sliceSizes[0] == 1 {
				hostOnly[id] = true
				continue
			}
		}
		if (node.opType == compute.OpTypeReduceProduct || node.opType == compute.OpTypeReduceSum ||
			node.opType == compute.OpTypeReduceMin || node.opType == compute.OpTypeReduceMax) &&
			len(node.inputs) == 1 && !node.shape.IsDynamic() && node.shape.Size() == 1 && node.shape.Rank() <= 1 &&
			(node.shape.DType == dtypes.Int32 || node.shape.DType == dtypes.Int64) &&
			hostOnly[node.inputs[0].id] && node.inputs[0].shape.Rank() == 1 {
			hostOnly[id] = true
			continue
		}
		if node.opType == compute.OpTypeConcatenate && len(node.inputs) >= 1 &&
			node.shape.Rank() == 1 && !node.shape.IsDynamic() && node.shape.Size() <= maxHostIntVecLen &&
			node.shape.DType.IsInt() {
			if cp, okCP := node.data.(concatParams); okCP && cp.axis == 0 {
				allHost := true
				anyHostOnly := false
				for _, in := range node.inputs {
					if hostOnly[in.id] {
						anyHostOnly = true
					} else if !isHostIntVecConst(in) {
						allHost = false
						break
					}
				}
				if allHost && anyHostOnly {
					hostOnly[id] = true
					continue
				}
			}
		}
		if node.opType == compute.OpTypeReshape && len(node.inputs) == 1 && hostOnly[node.inputs[0].id] &&
			!node.shape.IsDynamic() && node.shape.DType.IsInt() && node.shape.DType == node.inputs[0].shape.DType &&
			(node.shape.IsScalar() || (node.shape.Rank() == 1 && node.shape.Size() <= maxHostIntVecLen)) {
			hostOnly[id] = true
			continue
		}
		isSize1 := !node.shape.IsDynamic() && node.shape.Size() == 1 && node.shape.Rank() <= 1
		if isSize1 && (node.shape.DType == dtypes.Int32 || node.shape.DType == dtypes.Int64) {
			switch node.opType {
			case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul,
				compute.OpTypeDiv, compute.OpTypeRem, compute.OpTypeMax, compute.OpTypeMin:
				if len(node.inputs) == 2 &&
					(hostOnly[node.inputs[0].id] || isHostScalarConst(node.inputs[0])) &&
					(hostOnly[node.inputs[1].id] || isHostScalarConst(node.inputs[1])) &&
					(hostOnly[node.inputs[0].id] || hostOnly[node.inputs[1].id]) {
					hostOnly[id] = true
				}
			case compute.OpTypeConvertDType:
				if len(node.inputs) == 1 && hostOnly[node.inputs[0].id] {
					hostOnly[id] = true
				}
			case compute.OpTypeWhere:
				if len(node.inputs) == 3 &&
					(hostOnly[node.inputs[0].id] || isHostBoolConst(node.inputs[0])) &&
					(hostOnly[node.inputs[1].id] || isHostScalarConst(node.inputs[1])) &&
					(hostOnly[node.inputs[2].id] || isHostScalarConst(node.inputs[2])) &&
					(hostOnly[node.inputs[0].id] || hostOnly[node.inputs[1].id] || hostOnly[node.inputs[2].id]) {
					hostOnly[id] = true
				}
			}
		} else if isSize1 && (node.shape.DType == dtypes.Float32 || node.shape.DType == dtypes.Float64) {
			switch node.opType {
			case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv, compute.OpTypeMax, compute.OpTypeMin:
				if len(node.inputs) == 2 &&
					(hostOnly[node.inputs[0].id] || isHostFloatConst(node.inputs[0])) &&
					(hostOnly[node.inputs[1].id] || isHostFloatConst(node.inputs[1])) &&
					(hostOnly[node.inputs[0].id] || hostOnly[node.inputs[1].id]) {
					hostOnly[id] = true
				}
			case compute.OpTypeCeil, compute.OpTypeFloor, compute.OpTypeRound, compute.OpTypeNeg, compute.OpTypeAbs, compute.OpTypeConvertDType:
				if len(node.inputs) == 1 && hostOnly[node.inputs[0].id] {
					hostOnly[id] = true
				}
			}
		} else if isSize1 && node.shape.DType == dtypes.Bool {
			switch node.opType {
			case compute.OpTypeEqual, compute.OpTypeEqualTotalOrder,
				compute.OpTypeNotEqual, compute.OpTypeNotEqualTotalOrder,
				compute.OpTypeLessThan, compute.OpTypeLessThanTotalOrder,
				compute.OpTypeLessOrEqual, compute.OpTypeLessOrEqualTotalOrder,
				compute.OpTypeGreaterThan, compute.OpTypeGreaterThanTotalOrder,
				compute.OpTypeGreaterOrEqual, compute.OpTypeGreaterOrEqualTotalOrder:
				if len(node.inputs) == 2 && node.inputs[0].shape.DType == node.inputs[1].shape.DType {
					if node.inputs[0].shape.DType.IsInt() &&
						(hostOnly[node.inputs[0].id] || isHostScalarConst(node.inputs[0])) &&
						(hostOnly[node.inputs[1].id] || isHostScalarConst(node.inputs[1])) &&
						(hostOnly[node.inputs[0].id] || hostOnly[node.inputs[1].id]) {
						hostOnly[id] = true
					} else if node.inputs[0].shape.DType == dtypes.Bool &&
						(hostOnly[node.inputs[0].id] || isHostBoolConst(node.inputs[0])) &&
						(hostOnly[node.inputs[1].id] || isHostBoolConst(node.inputs[1])) &&
						(hostOnly[node.inputs[0].id] || hostOnly[node.inputs[1].id]) {
						hostOnly[id] = true
					}
				}
			case compute.OpTypeLogicalAnd, compute.OpTypeLogicalOr, compute.OpTypeLogicalXor:
				if len(node.inputs) == 2 &&
					(hostOnly[node.inputs[0].id] || isHostBoolConst(node.inputs[0])) &&
					(hostOnly[node.inputs[1].id] || isHostBoolConst(node.inputs[1])) &&
					(hostOnly[node.inputs[0].id] || hostOnly[node.inputs[1].id]) {
					hostOnly[id] = true
				}
			case compute.OpTypeLogicalNot:
				if len(node.inputs) == 1 && hostOnly[node.inputs[0].id] {
					hostOnly[id] = true
				}
			}
		}
	}
	// Propagate non-hostOnly requirements backward so any node consumed on GPU (or captured)
	// materializes a device buffer.
	for step := len(fn.nodes) - 1; step >= 0; step-- {
		if !live[step] {
			continue
		}
		node := fn.nodes[step]
		for _, capList := range node.closureCaptures {
			for _, capNode := range capList {
				hostOnly[capNode.id] = false
			}
		}
		if hostOnly[step] {
			continue
		}
		minHostSpecArg := len(node.inputs) // default: no input is host-only
		switch node.opType {
		case compute.OpTypeDynamicReshape, compute.OpTypeDynamicBroadcastInDim, compute.OpTypeRNGBitGenerator:
			minHostSpecArg = 1
		case compute.OpTypeDynamicIota:
			minHostSpecArg = 0
		case compute.OpTypeDynamicPad:
			minHostSpecArg = 2
		}
		for argIdx, in := range node.inputs {
			if argIdx < minHostSpecArg {
				hostOnly[in.id] = false
			}
		}
	}

	// Upload live host-backed constants to GPU VRAM once at Compile() time.
	constBufs := make(map[int]*Buffer)
	cleanupConsts := func() {
		for _, cb := range constBufs {
			_ = cb.finalizeLocked()
		}
	}
	for _, node := range fn.nodes {
		if node.opType != compute.OpTypeConstant {
			continue
		}
		if !live[node.id] {
			if node.constBuf != nil {
				_ = node.constBuf.finalizeLocked()
				node.constBuf = nil
			}
			node.constBytes = nil
			continue
		}
		if node.sharedConst != nil {
			cb, err := node.sharedConst.aliasBufferLocked(deviceNum)
			if err != nil {
				cleanupConsts()
				return nil, errors.Wrapf(err, "backend %q: Compile(%q): shared constant %s", BackendName, b.name, node.shape)
			}
			if !cb.shape.Equal(node.shape) {
				aliased, aErr := cb.aliasWithShapeLocked(node.shape)
				_ = cb.finalizeLocked()
				if aErr != nil {
					cleanupConsts()
					return nil, errors.Wrapf(aErr, "backend %q: Compile(%q): alias shared constant %s", BackendName, b.name, node.shape)
				}
				aliased.hasHostScalarInt = false
				aliased.hasHostScalarBool = false
				aliased.hostIntVec = nil
				if scalarInt, ok := decodeScalarIntBytes(node.shape, node.sharedConst.hostScalarBytes()); ok {
					aliased.hasHostScalarInt = true
					aliased.hostScalarInt = scalarInt
				}
				cb = aliased
			}
			constBufs[node.id] = cb
			continue
		}
		if node.constBuf != nil {
			constBufs[node.id] = node.constBuf
			node.constBuf = nil
			continue
		}
		scalarIntVal, hasScalarInt := decodeScalarIntBytes(node.shape, node.constBytes)
		scalarFloatVal, hasScalarFloat := decodeScalarFloatBytes(node.shape, node.constBytes)
		hostIntVec, hasHostIntVec := decodeHostIntVecBytes(node.shape, node.constBytes)
		hasScalarBool := node.shape.IsScalar() && node.shape.DType == dtypes.Bool && len(node.constBytes) >= 1
		scalarBoolVal := hasScalarBool && node.constBytes[0] != 0
		var cb *Buffer
		err := b.backend.devCtx.WithContext(func() error {
			copyStream := b.backend.devCtx.CopyStream()
			var allocErr error
			cb, allocErr = b.backend.newDeviceBufferOnStreamInContextLocked(deviceNum, node.shape, copyStream)
			if allocErr != nil {
				return allocErr
			}
			if len(node.constBytes) == 0 {
				return nil
			}
			dstPtr, ptrErr := cb.devicePtrLocked()
			if ptrErr != nil {
				_ = cb.finalizeOnStreamInContextLocked(copyStream)
				return ptrErr
			}
			if err := b.backend.api.MemcpyHtoDAsync(dstPtr, unsafe.Pointer(unsafe.SliceData(node.constBytes)), uintptr(len(node.constBytes)), copyStream); err != nil {
				_ = cb.finalizeOnStreamInContextLocked(copyStream)
				return err
			}
			if err := b.backend.api.StreamSynchronize(copyStream); err != nil {
				_ = cb.finalizeOnStreamInContextLocked(copyStream)
				return err
			}
			return nil
		})
		runtime.KeepAlive(node.constBytes)
		if err != nil {
			cleanupConsts()
			return nil, errors.Wrapf(err, "backend %q: Compile(%q): H2D constant %s", BackendName, b.name, node.shape)
		}
		if hasScalarInt {
			cb.hasHostScalarInt = true
			cb.hostScalarInt = scalarIntVal
		}
		if hasScalarFloat {
			cb.hasHostScalarFloat = true
			cb.hostScalarFloat = scalarFloatVal
		}
		if hasHostIntVec {
			cb.hostIntVec = hostIntVec
			if len(hostIntVec) == 1 {
				cb.hasHostScalarInt = true
				cb.hostScalarInt = hostIntVec[0]
			}
		}
		if hasScalarBool {
			cb.hasHostScalarBool = true
			cb.hostScalarBool = scalarBoolVal
		}
		node.constBytes = nil
		constBufs[node.id] = cb
	}

	var cachedWeightNodes []int
	for id, node := range fn.nodes {
		if !live[id] || isOutput[id] || node.opType != compute.OpTypeTranspose || len(node.inputs) != 1 {
			continue
		}
		if tp, ok := node.data.(transposeParams); ok && tp.cacheWeight &&
			node.inputs[0].opType == compute.OpTypeParameter && len(tp.permutation) == 4 &&
			!node.inputs[0].shape.IsDynamic() {
			cachedWeightNodes = append(cachedWeightNodes, id)
		}
	}

	cf := &compiledFunc{
		fn:                  fn,
		name:                fn.name,
		nodes:               fn.nodes,
		constBufs:           constBufs,
		inputNames:          inputNames,
		inputShapes:         inputShapes,
		outputIDs:           outputIDs,
		outputShapes:        outputShapes,
		lastUse:             lastUse,
		isOutput:            isOutput,
		nodeHasDynamic:      nodeHasDynamic,
		live:                live,
		hostOnly:            hostOnly,
		fusedActMul:         fusedActMul,
		fusedGatedDense:     optState.FusedGatedDense,
		fusedMultiDense:     optState.FusedMultiDense,
		multiDenseSkipped:   optState.MultiDenseSkipped,
		fusedElemVM:         optState.FusedElemVM,
		fusedMultiElemVM:    optState.FusedMultiElemVM,
		fusedElemVMReduce:   optState.FusedElemVMReduce,
		elemVMSkipped:       optState.ElemVMSkipped,
		fusedMultiSlice:     optState.FusedMultiSlice,
		multiSliceSkipped:   optState.MultiSliceSkipped,
		fusedDUSChain:       optState.FusedDUSChain,
		fusedQKVPrep:        optState.FusedQKVPrep,
		qkvPrepSkipped:      optState.QKVPrepSkipped,
		fusedConv1DStep:       optState.FusedConv1DStep,
		conv1DStepSkipped:     optState.Conv1DStepSkipped,
		fusedLinearAttnHist:   optState.FusedLinearAttnHist,
		linearAttnHistSkipped: optState.LinearAttnHistSkipped,
		layerNormSumSkipped:   optState.LayerNormSumSkipped,
		cachedWeightNodes:   cachedWeightNodes,
		constHoisted:        make([]bool, len(fn.nodes)),
	}
	if err := b.backend.prepareMergedWeightsLocked(cf, deviceNum); err != nil {
		cleanupConsts()
		return nil, err
	}
	if err := b.backend.prepareRepackedGGMLWeightsLocked(cf, deviceNum); err != nil {
		for _, mb := range cf.mergedWeights {
			_ = mb.finalizeLocked()
		}
		cleanupConsts()
		return nil, err
	}
	return cf, nil
}

// Compile validates and lowers the recorded graph (and all sub-functions/closures) into a runnable *Executable.
func (b *Builder) Compile() (compute.Executable, error) {
	if !b.backend.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Builder.Compile(%q)", BackendName, b.name)
	}
	defer b.backend.lifecycle.Leave()

	if b.compiled {
		return nil, errors.Errorf("backend %q: Builder %q has already been compiled", BackendName, b.name)
	}
	if !b.mainFn.returned {
		return nil, errors.Errorf("backend %q: Builder %q: Main().Return() must be called before Compile()", BackendName, b.name)
	}
	b.compiled = true

	optimizeControlFlow(b)

	deviceNum := compute.DeviceNum(b.backend.cfg.deviceOrdinal)
	compiledMap := make(map[*Function]*compiledFunc, len(b.functions))
	var allCompiled []*compiledFunc
	cleanupAll := func() {
		for _, cf := range allCompiled {
			for _, cb := range cf.constBufs {
				_ = cb.finalizeLocked()
			}
		}
	}

	for _, fn := range b.functions {
		if !fn.returned {
			continue // unreturned unused helper/closure
		}
		cf, err := b.compileFunctionLocked(fn, deviceNum)
		if err != nil {
			cleanupAll()
			return nil, err
		}
		compiledMap[fn] = cf
		allCompiled = append(allCompiled, cf)
	}

	mainCF := compiledMap[b.mainFn]
	exec := &Executable{
		backend:            b.backend,
		name:               b.name,
		mainFn:             mainCF,
		compiledMap:        compiledMap,
		allCompiled:        allCompiled,
		graphCaches:        make([]*laneGraphCache, len(b.backend.allLanes)),
		closureGraphCaches: make([]map[*compiledFunc]*laneGraphCache, len(b.backend.allLanes)),
	}
	for _, cf := range allCompiled {
		exec.hoistConstExprsLocked(cf, deviceNum)
	}
	for _, cf := range allCompiled {
		exec.preFoldScaledDenseLocked(cf, deviceNum)
	}
	for _, cf := range allCompiled {
		planLayerNormQ8Fusion(cf)
		analyzeCUDAGraphEligibility(cf)
		if cf != mainCF && cf.graphCapturable {
			analyzeClosureHostEval(cf)
		}
	}
	for _, cf := range allCompiled {
		mergeCompiledFuncFusionAnnotations(cf)
	}
	b.backend.compiledExecCount.Add(1)
	if hasCompiledAnnotations(allCompiled) {
		b.backend.annotatedExecCount.Add(1)
	}
	exec.trackHandle = b.backend.execTracker.Track(exec)
	return exec, nil
}

// Function implements compute.Function for the CUDA backend.
type Function struct {
	notimplemented.Function

	builder         *Builder
	name            string
	parent          *Function
	nodes           []*irNode
	params          []*irNode
	outputs         []*irNode
	returned        bool
	capturedParents []*irNode
	capturedLocals  []*irNode
	importedConsts  map[*sharedConstData]*irNode

	knownAxes   sets.Set[string]
	axisSources map[string]dynamicAxisSource
}

var _ compute.Function = (*Function)(nil)

func newFunction(builder *Builder, name string, parent *Function, errFn func(compute.OpType) error) *Function {
	return &Function{
		Function: notimplemented.Function{ErrFn: errFn},
		builder:  builder,
		name:     name,
		parent:   parent,
	}
}

// Name returns the function name ("" for closures).
func (f *Function) Name() string {
	return f.name
}

// Builder returns the owning builder.
func (f *Function) Builder() compute.Builder {
	return f.builder
}

// Parent returns the parent function for closures, or nil for top-level functions.
func (f *Function) Parent() compute.Function {
	if f.parent == nil {
		return nil
	}
	return f.parent
}

// Closure creates a new closure function nested inside f that may capture values from ancestor scopes.
func (f *Function) Closure() (compute.Function, error) {
	if f.builder.backend.IsFinalized() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Closure", BackendName)
	}
	if f.builder.compiled {
		return nil, errors.Errorf("backend %q: builder %q already compiled", BackendName, f.builder.name)
	}
	closure := newFunction(f.builder, "", f, f.builder.errFn)
	f.builder.functions = append(f.builder.functions, closure)
	return closure, nil
}

func (f *Function) rootFn() *Function {
	r := f
	for r.parent != nil {
		r = r.parent
	}
	return r
}

func (f *Function) isAncestorOf(other *Function) bool {
	for cur := other; cur != nil; cur = cur.parent {
		if cur == f {
			return true
		}
	}
	return false
}

func (f *Function) knownDynamicAxisNames() sets.Set[string] {
	root := f.rootFn()
	if root.knownAxes == nil {
		root.knownAxes = sets.Make[string]()
	}
	return root.knownAxes
}

func (f *Function) registerDynamicAxes(n *irNode) {
	if !n.shape.Ok() || !n.shape.IsDynamic() {
		return
	}
	root := f.rootFn()
	if root.knownAxes == nil {
		root.knownAxes = sets.Make[string]()
	}
	if root.axisSources == nil {
		root.axisSources = make(map[string]dynamicAxisSource)
	}
	for d, dim := range n.shape.Dimensions {
		if dim != shapes.DynamicDim {
			continue
		}
		name := n.shape.AxisName(d)
		if name == "" {
			continue
		}
		root.knownAxes.Insert(name)
		if _, exists := root.axisSources[name]; !exists {
			root.axisSources[name] = dynamicAxisSource{node: n, axis: d}
		}
	}
}

func (f *Function) dynamicAxisValue(name string) (*irNode, bool, error) {
	root := f.rootFn()
	src, ok := root.axisSources[name]
	if !ok {
		return nil, false, nil
	}
	v, err := f.DynamicDimensionSize(src.node, src.axis)
	if err != nil {
		return nil, false, err
	}
	return v.(*irNode), true, nil
}

func (f *Function) checkWritable(op string) error {
	if f.builder.backend.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "backend %q: %s", BackendName, op)
	}
	if f.returned {
		return errors.Errorf("backend %q: function %q already returned (cannot add %s)", BackendName, f.name, op)
	}
	if f.builder.compiled {
		return errors.Errorf("backend %q: builder %q already compiled (cannot add %s)", BackendName, f.builder.name, op)
	}
	return nil
}

// captureFromAncestor imports a node defined in an ancestor function into f via proxy captured nodes.
func (f *Function) captureFromAncestor(ancestorNode *irNode) (*irNode, error) {
	if ancestorNode.fn == f {
		return ancestorNode, nil
	}
	if f.parent == nil {
		return nil, errors.Errorf("backend %q: value does not belong to function %q", BackendName, f.name)
	}
	// First ensure the immediate parent has the node (capturing recursively through nested closures).
	parentNode, err := f.parent.captureFromAncestor(ancestorNode)
	if err != nil {
		return nil, err
	}
	for i, existing := range f.capturedParents {
		if existing == parentNode {
			return f.capturedLocals[i], nil
		}
	}
	capIdx := len(f.capturedParents)
	proxy := f.addNode(&irNode{
		opType:     compute.OpTypeInvalid,
		shape:      parentNode.shape.Clone(),
		isCaptured: true,
		captureIdx: capIdx,
	})
	f.capturedParents = append(f.capturedParents, parentNode)
	f.capturedLocals = append(f.capturedLocals, proxy)
	return proxy, nil
}

func (f *Function) unwrapNode(v compute.Value, op string) (*irNode, error) {
	n, ok := v.(*irNode)
	if !ok || n == nil || n.fn == nil {
		return nil, errors.Errorf("backend %q: %s: invalid compute.Value %T", BackendName, op, v)
	}
	if n.fn == f {
		if n.id < 0 || n.id >= len(f.nodes) || f.nodes[n.id] != n {
			return nil, errors.Errorf("backend %q: %s: value does not belong to function %q", BackendName, op, f.name)
		}
		return n, nil
	}
	if n.fn.isAncestorOf(f) {
		return f.captureFromAncestor(n)
	}
	if n.opType == compute.OpTypeConstant && n.sharedConst != nil && n.sharedConst.backend == f.builder.backend {
		if f.importedConsts == nil {
			f.importedConsts = make(map[*sharedConstData]*irNode)
		}
		if existing, ok := f.importedConsts[n.sharedConst]; ok {
			return existing, nil
		}
		local := f.addNode(&irNode{
			opType:      compute.OpTypeConstant,
			shape:       n.shape.Clone(),
			sharedConst: n.sharedConst,
		})
		f.importedConsts[n.sharedConst] = local
		return local, nil
	}
	return nil, errors.Errorf("backend %q: %s: value does not belong to function %q or its ancestors", BackendName, op, f.name)
}

func (f *Function) addNode(n *irNode) *irNode {
	n.id = len(f.nodes)
	n.fn = f
	if ann := f.builder.CurrentAnnotation(); ann != nil {
		n.annotations = profile.AppendAnnotation(n.annotations, ann, compute.OpTypeInvalid)
	}
	f.nodes = append(f.nodes, n)
	f.registerDynamicAxes(n)
	return n
}

func (f *Function) addMultiOutputNode(opType compute.OpType, outShapes []shapes.Shape, inputs []*irNode, data any) []*irNode {
	parent := f.addNode(&irNode{
		opType:        opType,
		inputs:        inputs,
		data:          data,
		isMultiOutput: true,
	})
	projs := make([]*irNode, len(outShapes))
	for i, s := range outShapes {
		projs[i] = f.addNode(&irNode{
			opType:     compute.OpTypeInvalid,
			shape:      s.Clone(),
			parentNode: parent,
			outputIdx:  i,
		})
	}
	parent.multiOutputs = projs
	return projs
}

// Shape returns the inferred shape of value v.
func (f *Function) Shape(v compute.Value) (shapes.Shape, error) {
	if f.builder.backend.IsFinalized() {
		return shapes.Invalid(), errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Function.Shape", BackendName)
	}
	n, ok := v.(*irNode)
	if !ok || n == nil || n.fn == nil {
		return shapes.Invalid(), errors.Errorf("backend %q: Shape: invalid value %T", BackendName, v)
	}
	if n.fn.builder != f.builder {
		if n.opType == compute.OpTypeConstant && n.sharedConst != nil && n.sharedConst.backend == f.builder.backend {
			return n.shape.Clone(), nil
		}
		return shapes.Invalid(), errors.Errorf("backend %q: Shape: invalid value %T", BackendName, v)
	}
	return n.shape.Clone(), nil
}

// Parameter creates a computation input parameter (supporting both static and dynamic shapes).
func (f *Function) Parameter(name string, shape shapes.Shape, sharding *compute.ShardingSpec) (compute.Value, error) {
	if err := f.checkWritable("Parameter"); err != nil {
		return nil, err
	}
	if !shape.Ok() {
		return nil, errors.Errorf("backend %q: Parameter(%q): invalid shape %s", BackendName, name, shape)
	}
	if !f.builder.backend.capabilities.DTypes[shape.DType] {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: Parameter(%q): unsupported dtype %s", BackendName, name, shape.DType)
	}
	n := f.addNode(&irNode{
		opType:    compute.OpTypeParameter,
		shape:     shape.Clone(),
		paramIdx:  len(f.params),
		paramName: name,
	})
	f.params = append(f.params, n)
	return n, nil
}

// Return marks the outputs of this function.
func (f *Function) Return(outputs []compute.Value, shardings []*compute.ShardingSpec) error {
	if err := f.checkWritable("Return"); err != nil {
		return err
	}
	nodes := make([]*irNode, len(outputs))
	for i, v := range outputs {
		n, err := f.unwrapNode(v, "Return")
		if err != nil {
			return err
		}
		nodes[i] = n
	}
	f.outputs = nodes
	f.returned = true
	return nil
}

// Constant creates a constant node backed by flat host slice data copied into the graph.
func (f *Function) Constant(flat any, dims ...int) (compute.Value, error) {
	if err := f.checkWritable("Constant"); err != nil {
		return nil, err
	}
	dt, _, err := dtypes.FromAnySlice(flat)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Constant", BackendName)
	}
	if !f.builder.backend.capabilities.DTypes[dt] {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: Constant unsupported dtype %s", BackendName, dt)
	}
	shape := shapes.Make(dt, dims...)
	srcBytes, err := dtypes.CheckAnySlice(flat, dt, shape.Size())
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Constant(%s)", BackendName, shape)
	}
	copied := make([]byte, len(srcBytes))
	copy(copied, srcBytes)
	scalarIntVal, hasScalarInt := decodeScalarIntBytes(shape, copied)
	scalarFloatVal, hasScalarFloat := decodeScalarFloatBytes(shape, copied)
	hostIntVec, _ := decodeHostIntVecBytes(shape, copied)
	hasScalarBool := shape.IsScalar() && shape.DType == dtypes.Bool && len(copied) >= 1
	scalarBoolVal := hasScalarBool && copied[0] != 0
	sc := &sharedConstData{
		backend:        f.builder.backend,
		shape:          shape.Clone(),
		bytes:          copied,
		hasScalarInt:   hasScalarInt,
		scalarIntVal:   scalarIntVal,
		hasScalarBool:  hasScalarBool,
		scalarBoolVal:  scalarBoolVal,
		hasScalarFloat: hasScalarFloat,
		scalarFloatVal: scalarFloatVal,
		hostIntVec:     hostIntVec,
		donated:        true,
	}
	if shape.Size() == 1 && len(copied) > 0 && len(copied) <= len(sc.scalarBytes) {
		copy(sc.scalarBytes[:], copied)
		sc.scalarBytesLen = uint8(len(copied))
	}
	return f.addNode(&irNode{
		opType:      compute.OpTypeConstant,
		shape:       shape,
		sharedConst: sc,
	}), nil
}

// ConstantFromBuffer creates a constant node backed by an existing CUDA buffer.
func (f *Function) ConstantFromBuffer(buf compute.Buffer, donate bool) (compute.Value, error) {
	if err := f.checkWritable("ConstantFromBuffer"); err != nil {
		return nil, err
	}
	b := f.builder.backend
	if !b.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: ConstantFromBuffer", BackendName)
	}
	defer b.lifecycle.Leave()

	cudaBuf, ok := buf.(*Buffer)
	if !ok || cudaBuf == nil {
		return nil, errors.Errorf("backend %q: ConstantFromBuffer: expected *cudabackend.Buffer, got %T", BackendName, buf)
	}
	if cudaBuf.backend != b {
		return nil, errors.Errorf("backend %q: ConstantFromBuffer: buffer belongs to a different backend", BackendName)
	}
	if _, err := cudaBuf.devicePtrLocked(); err != nil {
		return nil, errors.Wrapf(err, "backend %q: ConstantFromBuffer", BackendName)
	}

	var constBuf *Buffer
	var err error
	if donate {
		constBuf, err = cudaBuf.adoptStorageLocked()
	} else {
		constBuf, err = cudaBuf.aliasWithShapeLocked(cudaBuf.shape)
	}
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: ConstantFromBuffer", BackendName)
	}

	sc := &sharedConstData{
		backend: b,
		shape:   constBuf.shape.Clone(),
		buf:     constBuf,
		donated: donate,
	}
	return f.addNode(&irNode{
		opType:      compute.OpTypeConstant,
		shape:       constBuf.shape.Clone(),
		sharedConst: sc,
	}), nil
}

// planLayerNormQ8Fusion identifies trailing-axis FusedLayerNorm / FusedActMul nodes whose
// output (directly or through zero-copy Reshape/DynamicReshape views) feeds a GGML
// FusedQuantizedDense, FusedGatedDense, or FusedMultiDense op, so the producer can emit
// SoA Q8_1 (M == 1) or SoA Q8_K (M >= 2, Q4_K/Q5_K) directly in the same kernel launch,
// eliminating standalone quant_x_to_q8_{1,k}_soa launches and activation read-backs.
func planLayerNormQ8Fusion(cf *compiledFunc) {
	n := len(cf.nodes)
	if n == 0 {
		return
	}
	rootID := make([]int, n)
	for i, node := range cf.nodes {
		rootID[i] = i
		if !cf.live[i] {
			continue
		}
		if (node.opType == compute.OpTypeReshape || node.opType == compute.OpTypeDynamicReshape) && len(node.inputs) >= 1 {
			in := node.inputs[0]
			if in.shape.Ok() && node.shape.Ok() && in.shape.DType == node.shape.DType {
				rootID[i] = rootID[in.id]
			}
		}
	}

	var emitQ8 []uint8
	var lastUse []int
	markConsumer := func(step int, xNode *irNode, K int, mode uint8) {
		if xNode == nil || K <= 0 || K%256 != 0 || !xNode.shape.Ok() || mode == q8EmitNone {
			return
		}
		if mode == q8EmitQ8_1 {
			if xNode.shape.IsDynamic() || xNode.shape.Size() != K {
				return
			}
		} else {
			// Q8_K supports static M >= 2 and dynamic-M (e.g. prefill / varying-block verify)
			// as long as the trailing dimension is static K (multiple of 256).
			if xNode.shape.Rank() < 2 || xNode.shape.Dimensions[xNode.shape.Rank()-1] != K {
				return
			}
			if !xNode.shape.IsDynamic() && xNode.shape.Size() < 2*K {
				return
			}
		}
		rid := rootID[xNode.id]
		root := cf.nodes[rid]
		if root == nil || !cf.live[rid] || !root.shape.Ok() || root.shape.DType != xNode.shape.DType {
			return
		}
		if mode == q8EmitQ8_1 {
			if root.shape.IsDynamic() || root.shape.Size() != K {
				return
			}
		} else {
			if !root.shape.IsDynamic() && !xNode.shape.IsDynamic() && root.shape.Size() != xNode.shape.Size() {
				return
			}
		}
		var vecElems int
		switch root.shape.DType {
		case dtypes.Float32:
			vecElems = 4
		case dtypes.Float16, dtypes.BFloat16:
			vecElems = 8
		default:
			return
		}
		eligible := false
		switch {
		case root.opType == compute.OpTypeFusedLayerNorm:
			p, ok := root.data.(fusedLayerNormParams)
			if ok && len(p.Axes) == 1 && p.Axes[0] == root.shape.Rank()-1 {
				normSize := root.shape.Dimensions[p.Axes[0]]
				maxVecs := 4096
				if root.shape.DType != dtypes.Float32 {
					maxVecs = 2048
				}
				if mode == q8EmitQ8_1 {
					// M == 1 Q8_1 supports both single-row (normSize == K) and multi-head norms
					// (e.g. Qwen3.5 RMSNormGated [1,1,32,128] -> K=4096) whenever normSize % 32 == 0.
					eligible = normSize > 0 && normSize%32 == 0 && normSize/vecElems <= maxVecs
				} else {
					eligible = normSize == K && normSize%256 == 0 && normSize/vecElems <= maxVecs
				}
			}
		case cf.fusedGatedDense != nil && cf.fusedGatedDense[rid].IsGGML:
			gd := cf.fusedGatedDense[rid]
			mb := cf.mergedWeights[rid]
			isRepacked := mb != nil && mb.storage != nil && mb.storage.repackFmt != repackNone
			eligible = mode == q8EmitQ8_1 && isRepacked && gd.QuantizedMatmul &&
				gd.ActType != compute.ActivationSwiGLU && gd.HalfDim == K && K%32 == 0
		case cf.fusedActMul != nil && cf.fusedActMul[rid] != compute.ActivationNone:
			// FusedActMul requires total elements to be a multiple of 256 (guaranteed when last dim is static K % 256 == 0).
			eligible = root.shape.Rank() >= 1 && root.shape.Dimensions[root.shape.Rank()-1] == K && K%256 == 0
		}
		if !eligible {
			return
		}
		if emitQ8 == nil {
			emitQ8 = make([]uint8, n)
			lastUse = make([]int, n)
		}
		if emitQ8[rid] != q8EmitNone && emitQ8[rid] != mode {
			// Conflicting Q8 format requirements on same producer; keep first.
			return
		}
		emitQ8[rid] = mode
		if step > lastUse[rid] {
			lastUse[rid] = step
		}
	}

	pickMode := func(xNode *irNode, K int, qt compute.GGMLQuantType, isRepacked bool, allowNativeM1 bool) uint8 {
		if xNode == nil || K <= 0 || K%256 != 0 || !xNode.shape.Ok() {
			return q8EmitNone
		}
		if !xNode.shape.IsDynamic() && xNode.shape.Size() == K {
			if isRepacked || allowNativeM1 {
				return q8EmitQ8_1
			}
			return q8EmitNone
		}
		// M >= 2 (or dynamic M): Q4_K and Q5_K use Q8_K SoA for both nano_m8 (M=2..8) and prefill MMQ (M>=9).
		if qt == compute.GGMLQ4_K || qt == compute.GGMLQ5_K {
			return q8EmitQ8_K
		}
		return q8EmitNone
	}

	for step, node := range cf.nodes {
		if !cf.live[step] || len(node.inputs) < 1 {
			continue
		}
		if gd, ok := cf.fusedGatedDense[step]; ok {
			mb := cf.mergedWeights[step]
			isRepacked := mb != nil && mb.storage != nil && mb.storage.repackFmt != repackNone
			if gd.IsGGML && gd.QuantizedMatmul && gd.ActType != compute.ActivationSwiGLU {
				mode := pickMode(node.inputs[0], gd.InDim, gd.GGMLType, isRepacked, gd.GGMLType == compute.GGMLQ4_K)
				markConsumer(step, node.inputs[0], gd.InDim, mode)
			}
			continue
		}
		if md, ok := cf.fusedMultiDense[step]; ok {
			mb := cf.mergedWeights[step]
			isRepacked := mb != nil && mb.storage != nil && mb.storage.repackFmt != repackNone
			if md.IsGGML && !md.IsLinear4Bit && md.QuantizedMatmul && len(md.MemberIDs) <= 4 {
				mode := pickMode(node.inputs[0], md.InDim, md.GGMLType, isRepacked, md.GGMLType == compute.GGMLQ4_K)
				markConsumer(step, node.inputs[0], md.InDim, mode)
			}
			continue
		}
		if _, skipped := cf.multiDenseSkipped[step]; skipped {
			continue
		}
		if node.opType == compute.OpTypeFusedQuantizedDense {
			p, ok := node.data.(fusedQuantizedDenseParams)
			if ok && p.wScheme == compute.QuantGGML &&
				p.quantizedMatmul && !p.xHasQuant && !p.outHasQuant &&
				p.activation.Type != compute.ActivationSwiGLU {
				var isRepacked bool
				if len(node.inputs) >= 2 && node.inputs[1] != nil {
					if cb := cf.constBufs[node.inputs[1].id]; cb != nil && cb.storage != nil && cb.storage.repackFmt != repackNone {
						isRepacked = true
					}
				}
				allowNativeM1 := p.wGGMLType == compute.GGMLQ4_K && !(p.info.N <= 4096 && p.info.K >= 2048)
				mode := pickMode(node.inputs[0], p.info.K, p.wGGMLType, isRepacked, allowNativeM1)
				markConsumer(step, node.inputs[0], p.info.K, mode)
			}
		}
	}

	if emitQ8 != nil {
		cf.lnEmitQ8SoA = emitQ8
		cf.q8RootID = rootID
		cf.lnQ8LastUse = lastUse
	}
}

var _ = slices.Clone[[]int]
