// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"runtime"
	"sort"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func (e *Executable) execCallInContext(node *irNode, argBufs []*Buffer, deviceNum compute.DeviceNum, stream driver.Stream, profSteps *[]profStep) ([]*Buffer, error) {
	p := node.data.(callParams)
	cf, ok := e.compiledMap[p.target]
	if !ok {
		return nil, errors.Errorf("backend %q: Call target %q not compiled", BackendName, p.target.name)
	}
	return e.execFuncInContextWithProf(cf, argBufs, nil, nil, nil, deviceNum, stream, nil, profSteps)
}

func (e *Executable) execIfInContext(node *irNode, predBuf *Buffer, capBufs [][]*Buffer, deviceNum compute.DeviceNum, stream driver.Stream, profSteps *[]profStep) ([]*Buffer, error) {
	pred, err := e.readScalarBoolInContext(predBuf, stream)
	if err != nil {
		return nil, err
	}
	p := node.data.(ifParams)
	branch := p.falseBranch
	caps := capBufs[1]
	if pred {
		branch = p.trueBranch
		caps = capBufs[0]
	}
	cf, ok := e.compiledMap[branch]
	if !ok {
		return nil, errors.Errorf("backend %q: If branch not compiled", BackendName)
	}
	return e.execFuncInContextWithProf(cf, nil, nil, caps, nil, deviceNum, stream, nil, profSteps)
}

type fastWhileCond struct {
	hasBoolParam bool
	boolParamIdx int

	hasIntCmp   bool
	cmpOp       compute.OpType
	intParamIdx int
	limitIsCap  bool
	limitCapIdx int
	limitConst  int64
}

func flipWhileCmp(op compute.OpType) compute.OpType {
	switch op {
	case compute.OpTypeLessThan, compute.OpTypeLessThanTotalOrder:
		return compute.OpTypeGreaterThan
	case compute.OpTypeLessOrEqual, compute.OpTypeLessOrEqualTotalOrder:
		return compute.OpTypeGreaterOrEqual
	case compute.OpTypeGreaterThan, compute.OpTypeGreaterThanTotalOrder:
		return compute.OpTypeLessThan
	case compute.OpTypeGreaterOrEqual, compute.OpTypeGreaterOrEqualTotalOrder:
		return compute.OpTypeLessOrEqual
	default:
		return op
	}
}

func matchFastWhileIntCmp(condCF *compiledFunc, node *irNode) (cmpOp compute.OpType, paramIdx int, isCap bool, capIdx int, constVal int64, ok bool) {
	if node == nil || len(node.inputs) != 2 {
		return 0, 0, false, 0, 0, false
	}
	switch node.opType {
	case compute.OpTypeLessThan, compute.OpTypeLessThanTotalOrder,
		compute.OpTypeLessOrEqual, compute.OpTypeLessOrEqualTotalOrder,
		compute.OpTypeGreaterThan, compute.OpTypeGreaterThanTotalOrder,
		compute.OpTypeGreaterOrEqual, compute.OpTypeGreaterOrEqualTotalOrder,
		compute.OpTypeEqual, compute.OpTypeEqualTotalOrder,
		compute.OpTypeNotEqual, compute.OpTypeNotEqualTotalOrder:
	default:
		return 0, 0, false, 0, 0, false
	}
	lhs, rhs := node.inputs[0], node.inputs[1]
	if !lhs.shape.IsScalar() || !rhs.shape.IsScalar() || !lhs.shape.DType.IsInt() || lhs.shape.DType != rhs.shape.DType {
		return 0, 0, false, 0, 0, false
	}
	matchLimit := func(lim *irNode) (isC bool, cIdx int, cVal int64, limOK bool) {
		if lim.isCaptured {
			return true, lim.captureIdx, 0, true
		}
		if lim.opType == compute.OpTypeConstant {
			if cb := condCF.constBufs[lim.id]; cb != nil && cb.hasHostScalarInt {
				return false, 0, cb.hostScalarInt, true
			}
		}
		return false, 0, 0, false
	}
	if lhs.opType == compute.OpTypeParameter {
		if isC, cIdx, cVal, limOK := matchLimit(rhs); limOK {
			return node.opType, lhs.paramIdx, isC, cIdx, cVal, true
		}
	}
	if rhs.opType == compute.OpTypeParameter {
		if isC, cIdx, cVal, limOK := matchLimit(lhs); limOK {
			return flipWhileCmp(node.opType), rhs.paramIdx, isC, cIdx, cVal, true
		}
	}
	return 0, 0, false, 0, 0, false
}

func detectFastWhileCond(condCF *compiledFunc) *fastWhileCond {
	if condCF == nil || len(condCF.outputIDs) != 1 {
		return nil
	}
	out := condCF.nodes[condCF.outputIDs[0]]
	if out.opType == compute.OpTypeParameter {
		return &fastWhileCond{hasBoolParam: true, boolParamIdx: out.paramIdx}
	}
	if cmpOp, pIdx, isCap, cIdx, cVal, ok := matchFastWhileIntCmp(condCF, out); ok {
		return &fastWhileCond{
			hasIntCmp:   true,
			cmpOp:       cmpOp,
			intParamIdx: pIdx,
			limitIsCap:  isCap,
			limitCapIdx: cIdx,
			limitConst:  cVal,
		}
	}
	if out.opType == compute.OpTypeLogicalAnd && len(out.inputs) == 2 {
		a, b := out.inputs[0], out.inputs[1]
		if a.opType == compute.OpTypeParameter && a.shape.IsScalar() && a.shape.DType == dtypes.Bool {
			if cmpOp, pIdx, isCap, cIdx, cVal, ok := matchFastWhileIntCmp(condCF, b); ok {
				return &fastWhileCond{
					hasBoolParam: true,
					boolParamIdx: a.paramIdx,
					hasIntCmp:    true,
					cmpOp:        cmpOp,
					intParamIdx:  pIdx,
					limitIsCap:   isCap,
					limitCapIdx:  cIdx,
					limitConst:   cVal,
				}
			}
		}
		if b.opType == compute.OpTypeParameter && b.shape.IsScalar() && b.shape.DType == dtypes.Bool {
			if cmpOp, pIdx, isCap, cIdx, cVal, ok := matchFastWhileIntCmp(condCF, a); ok {
				return &fastWhileCond{
					hasBoolParam: true,
					boolParamIdx: b.paramIdx,
					hasIntCmp:    true,
					cmpOp:        cmpOp,
					intParamIdx:  pIdx,
					limitIsCap:   isCap,
					limitCapIdx:  cIdx,
					limitConst:   cVal,
				}
			}
		}
	}
	return nil
}

// evalIntGuard checks fc's integer bound comparison purely on the host if available.
// Returns (keepGoing, resolved).
func (fc *fastWhileCond) evalIntGuard(state []*Buffer, condCaps []*Buffer) (bool, bool) {
	if fc == nil || !fc.hasIntCmp {
		return true, true
	}
	sb := state[fc.intParamIdx]
	if sb == nil || !sb.hasHostScalarInt {
		return false, false
	}
	lim := fc.limitConst
	if fc.limitIsCap {
		cb := condCaps[fc.limitCapIdx]
		if cb == nil || !cb.hasHostScalarInt {
			return false, false
		}
		lim = cb.hostScalarInt
	}
	return evalHostScalarIntCompare(fc.cmpOp, sb.hostScalarInt, lim)
}

func (e *Executable) execWhileInContext(parentCF *compiledFunc, node *irNode, initBufs []*Buffer, initOwned []bool, capBufs [][]*Buffer, deviceNum compute.DeviceNum, stream driver.Stream, profSteps *[]profStep) ([]*Buffer, error) {
	p := node.data.(whileParams)
	condCF, ok := e.compiledMap[p.cond]
	if !ok {
		return nil, errors.Errorf("backend %q: While cond closure not compiled", BackendName)
	}
	bodyCF, ok := e.compiledMap[p.body]
	if !ok {
		return nil, errors.Errorf("backend %q: While body closure not compiled", BackendName)
	}

	condCaps := capBufs[0]
	bodyCaps := capBufs[1]
	state := make([]*Buffer, len(initBufs))
	copy(state, initBufs)
	stateOwned := make([]bool, len(initBufs))
	if len(initOwned) == len(initBufs) {
		copy(stateOwned, initOwned)
	}

	freeOwnedState := func(consumed []bool) {
		for i, b := range state {
			if b != nil && stateOwned[i] && (consumed == nil || !consumed[i]) {
				_ = b.finalizeOnStreamInContextLocked(stream)
			}
			state[i] = nil
			stateOwned[i] = false
		}
	}

	donate := make([]bool, len(state))
	consumedDonate := make([]bool, len(state))
	lane := e.backend.laneForStream(stream)
	canGraphBody := lane != nil && profSteps == nil && e.backend.cfg.useCUDAGraph && e.backend.api.HasGraphAPI() && bodyCF.graphCapturable
	var capIsConst []bool
	var loopCapState *whileLoopCapState
	if canGraphBody {
		if len(node.closureCaptures) > 1 && len(node.closureCaptures[1]) == len(bodyCaps) {
			capIsConst = make([]bool, len(bodyCaps))
			for i, cn := range node.closureCaptures[1] {
				// Constants, Parameters (model weights with stable device pointers), and
				// constant-hoisted nodes keep identical VRAM pointers across calls; only
				// runtime-computed activations (e.g. encoder K/V projections) need staging.
				capIsConst[i] = cn.opType == compute.OpTypeConstant ||
					cn.opType == compute.OpTypeParameter ||
					(parentCF != nil && len(parentCF.constHoisted) > cn.id && parentCF.constHoisted[cn.id])
			}
		}
		loopCapState = initWhileLoopCapState(bodyCaps)
	}

	// Detect fast-path counted / boolean-flag cond closures (e.g., `state[bool]` or
	// `LogicalAnd(state[bool], LessThan(state[iter], limit))`) to skip condCF GPU launches.
	var fastCond *fastWhileCond
	if profSteps == nil {
		if fc := detectFastWhileCond(condCF); fc != nil {
			fcCopy := *fc
			if fcCopy.hasIntCmp && fcCopy.limitIsCap {
				cb := condCaps[fcCopy.limitCapIdx]
				if cb != nil && cb.hasHostScalarInt {
					fcCopy.limitIsCap = false
					fcCopy.limitConst = cb.hostScalarInt
				} else if cb != nil && cb.shape.Size() == 1 && cb.shape.DType.IsInt() {
					// Read the loop-invariant trip-count bound once before iteration 0 (avoiding
					// any mutation of shared capture buffers) so every iteration skips condCF GPU ops.
					if limVal, rErr := e.readScalarIntInContext(cb, stream); rErr == nil {
						fcCopy.limitIsCap = false
						fcCopy.limitConst = int64(limVal)
					}
				}
			}
			fastCond = &fcCopy
		}
	}

	for {
		var keepGoing bool
		var err error
		condEvaluated := false
		if fastCond != nil {
			if intOK, resolved := fastCond.evalIntGuard(state, condCaps); resolved {
				if !intOK {
					keepGoing = false
					condEvaluated = true
				} else if !fastCond.hasBoolParam {
					keepGoing = true
					condEvaluated = true
				} else {
					keepGoing, err = e.readScalarBoolInContext(state[fastCond.boolParamIdx], stream)
					if err != nil {
						freeOwnedState(nil)
						return nil, err
					}
					condEvaluated = true
				}
			}
		}
		if !condEvaluated {
			condOuts, cErr := e.execFuncInContextWithProf(condCF, state, nil, condCaps, nil, deviceNum, stream, nil, profSteps)
			if cErr != nil {
				freeOwnedState(nil)
				return nil, cErr
			}
			keepGoing, err = e.readScalarBoolInContext(condOuts[0], stream)
			_ = condOuts[0].finalizeOnStreamInContextLocked(stream)
			if err != nil {
				freeOwnedState(nil)
				return nil, err
			}
		}
		if !keepGoing {
			// Return owned copies for any state entries that are still borrowed.
			for i, b := range state {
				if !stateOwned[i] {
					cp, err := e.backend.copyBufferOnStreamInContextLocked(b, deviceNum, stream)
					if err != nil {
						freeOwnedState(nil)
						return nil, err
					}
					state[i] = cp
					stateOwned[i] = true
				}
			}
			return state, nil
		}

		// Donate uniquely-owned state buffers to bodyCF so ops like DynamicUpdateSlice and
		// state recurrences can overwrite buffers in-place without allocating/copying every step.
		for i, b := range state {
			consumedDonate[i] = false
			canDonate := b != nil && stateOwned[i] && b.isUniquelyOwnedLocked()
			if canDonate {
				for j, other := range state {
					if j != i && other != nil && other.storage == b.storage {
						canDonate = false
						break
					}
				}
			}
			if canDonate {
				for _, capBuf := range bodyCaps {
					if capBuf != nil && capBuf.storage == b.storage {
						canDonate = false
						break
					}
				}
			}
			donate[i] = canDonate
		}

		if canGraphBody && fastCond != nil {
			var fastState []*Buffer
			var done bool
			var fErr error
			if !p.hasVaryingShape {
				fastState, done, fErr = e.tryRunInArenaWhileLoop(bodyCF, lane, fastCond, condCaps, state, stateOwned, donate, bodyCaps, deviceNum, loopCapState)
			} else {
				fastState, done, fErr = e.tryRunInArenaVaryingWhileLoop(bodyCF, lane, fastCond, condCaps, state, stateOwned, donate, bodyCaps, deviceNum, loopCapState)
			}
			if fErr != nil {
				freeOwnedState(nil)
				return nil, fErr
			}
			if done {
				return fastState, nil
			}
			if fastState != nil && len(fastState) == len(state) && &fastState[0] != &state[0] {
				state = fastState
				for i := range stateOwned {
					stateOwned[i] = true
				}
				continue
			}
		}

		var nextState []*Buffer
		var handled bool
		if canGraphBody {
			nextState, handled, err = e.execClosureWithCUDAGraphInContext(bodyCF, lane, state, donate, bodyCaps, capIsConst, p.hasVaryingShape, deviceNum, consumedDonate, loopCapState)
		}
		if !handled && err == nil {
			nextState, err = e.execFuncInContextWithProf(bodyCF, state, donate, bodyCaps, nil, deviceNum, stream, consumedDonate, profSteps)
		}
		freeOwnedState(consumedDonate)
		if err != nil {
			return nil, err
		}
		state = nextState
		for i := range stateOwned {
			stateOwned[i] = true
		}
	}
}

// detectSimpleSortComparator checks if compFn is a standard single-op ascending/descending
// comparison on key tensor 0 (param 0 vs param 1), avoiding per-comparison GPU calls.
func detectSimpleSortComparator(compFn *Function) (op compute.OpType, ok bool) {
	if len(compFn.outputs) != 1 || len(compFn.params) < 2 {
		return compute.OpTypeInvalid, false
	}
	out := compFn.outputs[0]
	switch out.opType {
	case compute.OpTypeLessThan, compute.OpTypeLessThanTotalOrder,
		compute.OpTypeGreaterThan, compute.OpTypeGreaterThanTotalOrder:
		if len(out.inputs) == 2 && out.inputs[0] == compFn.params[0] && out.inputs[1] == compFn.params[1] {
			return out.opType, true
		}
	}
	return compute.OpTypeInvalid, false
}

func (e *Executable) execSortInContext(node *irNode, inBufs []*Buffer, capBufs [][]*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) ([]*Buffer, error) {
	p := node.data.(sortParams)
	axis := p.axis
	firstShape := inBufs[0].shape
	rank := firstShape.Rank()
	axisSize := firstShape.Dimensions[axis]

	// Allocate output buffers; copy directly if axisSize <= 1 or zero-sized.
	outBufs := make([]*Buffer, len(inBufs))
	cleanupOut := func() {
		for _, ob := range outBufs {
			if ob != nil {
				_ = ob.finalizeOnStreamInContextLocked(stream)
			}
		}
	}
	for i, in := range inBufs {
		ob, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, in.shape, stream)
		if err != nil {
			cleanupOut()
			return nil, err
		}
		outBufs[i] = ob
	}
	if firstShape.IsZeroSize() || axisSize <= 1 {
		for i, in := range inBufs {
			if err := e.execCopyBytesInContext(in, outBufs[i], stream); err != nil {
				cleanupOut()
				return nil, err
			}
		}
		return outBufs, nil
	}

	// Pull tensors to host for sorting along axis (fast native comparator when detected, else closure).
	hostData := make([][]byte, len(inBufs))
	for i, in := range inBufs {
		nBytes := int(in.shape.ByteSize())
		hostData[i] = make([]byte, nBytes)
		ptr, err := in.devicePtrLocked()
		if err != nil {
			cleanupOut()
			return nil, err
		}
		if err := e.backend.api.MemcpyDtoHAsync(unsafe.Pointer(&hostData[i][0]), ptr, uintptr(nBytes), stream); err != nil {
			cleanupOut()
			return nil, err
		}
	}
	if err := e.backend.api.StreamSynchronize(stream); err != nil {
		cleanupOut()
		return nil, err
	}

	outerSize := 1
	for d := range axis {
		outerSize *= firstShape.Dimensions[d]
	}
	innerSize := 1
	for d := axis + 1; d < rank; d++ {
		innerSize *= firstShape.Dimensions[d]
	}

	simpleOp, isSimple := detectSimpleSortComparator(p.comparator)
	compCF := e.compiledMap[p.comparator]
	compCaps := capBufs[0]

	var compScalars []*Buffer
	if !isSimple {
		compScalars = make([]*Buffer, 2*len(inBufs))
		for i, in := range inBufs {
			var err error
			compScalars[2*i], err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(in.shape.DType), stream)
			if err != nil {
				cleanupOut()
				return nil, err
			}
			compScalars[2*i+1], err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(in.shape.DType), stream)
			if err != nil {
				cleanupOut()
				return nil, err
			}
		}
		defer func() {
			for _, sb := range compScalars {
				if sb != nil {
					_ = sb.finalizeOnStreamInContextLocked(stream)
				}
			}
		}()
	}

	indices := make([]int, axisSize)
	keyDT := inBufs[0].shape.DType
	keyBytes := hostData[0]

	for outer := range outerSize {
		for inner := range innerSize {
			base := outer*axisSize*innerSize + inner
			for k := range axisSize {
				indices[k] = k
			}

			var sortErr error
			lessFn := func(i, j int) bool {
				if sortErr != nil {
					return false
				}
				offI := base + indices[i]*innerSize
				offJ := base + indices[j]*innerSize
				if isSimple {
					return compareHostElements(keyDT, keyBytes, offI, offJ, simpleOp)
				}
				for tIdx, in := range inBufs {
					eb := in.shape.DType.Size()
					if err := e.uploadHostBytesInContext(hostData[tIdx][offI*eb:(offI+1)*eb], compScalars[2*tIdx], stream); err != nil {
						sortErr = err
						return false
					}
					if err := e.uploadHostBytesInContext(hostData[tIdx][offJ*eb:(offJ+1)*eb], compScalars[2*tIdx+1], stream); err != nil {
						sortErr = err
						return false
					}
				}
				outs, err := e.execFuncInContext(compCF, compScalars, nil, compCaps, deviceNum, stream)
				if err != nil {
					sortErr = err
					return false
				}
				res, err := e.readScalarBoolInContext(outs[0], stream)
				_ = outs[0].finalizeOnStreamInContextLocked(stream)
				if err != nil {
					sortErr = err
					return false
				}
				return res
			}

			if p.isStable {
				sort.SliceStable(indices, lessFn)
			} else {
				sort.Slice(indices, lessFn)
			}
			if sortErr != nil {
				cleanupOut()
				return nil, sortErr
			}

			// Permute each tensor's slice along axis in hostData.
			for tIdx, in := range inBufs {
				eb := in.shape.DType.Size()
				tmp := make([]byte, axisSize*eb)
				for k, srcIdx := range indices {
					srcOff := (base + srcIdx*innerSize) * eb
					copy(tmp[k*eb:(k+1)*eb], hostData[tIdx][srcOff:srcOff+eb])
				}
				for k := range axisSize {
					dstOff := (base + k*innerSize) * eb
					copy(hostData[tIdx][dstOff:dstOff+eb], tmp[k*eb:(k+1)*eb])
				}
			}
		}
	}

	// Upload sorted tensors back to GPU.
	for i := range inBufs {
		if err := e.uploadHostBytesInContext(hostData[i], outBufs[i], stream); err != nil {
			cleanupOut()
			return nil, err
		}
		runtime.KeepAlive(hostData[i])
	}
	return outBufs, nil
}

func compareHostElements(dt dtypes.DType, raw []byte, idxA, idxB int, op compute.OpType) bool {
	base := unsafe.Pointer(unsafe.SliceData(raw))
	desc := op == compute.OpTypeGreaterThan || op == compute.OpTypeGreaterThanTotalOrder
	switch dt {
	case dtypes.Float32:
		a := *(*float32)(unsafe.Add(base, uintptr(idxA)*4))
		b := *(*float32)(unsafe.Add(base, uintptr(idxB)*4))
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Float64:
		a := *(*float64)(unsafe.Add(base, uintptr(idxA)*8))
		b := *(*float64)(unsafe.Add(base, uintptr(idxB)*8))
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Float16:
		a := (*(*float16.Float16)(unsafe.Add(base, uintptr(idxA)*2))).Float32()
		b := (*(*float16.Float16)(unsafe.Add(base, uintptr(idxB)*2))).Float32()
		if desc {
			return a > b
		}
		return a < b
	case dtypes.BFloat16:
		a := (*(*bfloat16.BFloat16)(unsafe.Add(base, uintptr(idxA)*2))).Float32()
		b := (*(*bfloat16.BFloat16)(unsafe.Add(base, uintptr(idxB)*2))).Float32()
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Int8:
		a := *(*int8)(unsafe.Add(base, uintptr(idxA)))
		b := *(*int8)(unsafe.Add(base, uintptr(idxB)))
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Int16:
		a := *(*int16)(unsafe.Add(base, uintptr(idxA)*2))
		b := *(*int16)(unsafe.Add(base, uintptr(idxB)*2))
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Int32:
		a := *(*int32)(unsafe.Add(base, uintptr(idxA)*4))
		b := *(*int32)(unsafe.Add(base, uintptr(idxB)*4))
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Int64:
		a := *(*int64)(unsafe.Add(base, uintptr(idxA)*8))
		b := *(*int64)(unsafe.Add(base, uintptr(idxB)*8))
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Uint8, dtypes.Bool:
		a := *(*uint8)(unsafe.Add(base, uintptr(idxA)))
		b := *(*uint8)(unsafe.Add(base, uintptr(idxB)))
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Uint16:
		a := *(*uint16)(unsafe.Add(base, uintptr(idxA)*2))
		b := *(*uint16)(unsafe.Add(base, uintptr(idxB)*2))
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Uint32:
		a := *(*uint32)(unsafe.Add(base, uintptr(idxA)*4))
		b := *(*uint32)(unsafe.Add(base, uintptr(idxB)*4))
		if desc {
			return a > b
		}
		return a < b
	case dtypes.Uint64:
		a := *(*uint64)(unsafe.Add(base, uintptr(idxA)*8))
		b := *(*uint64)(unsafe.Add(base, uintptr(idxB)*8))
		if desc {
			return a > b
		}
		return a < b
	default:
		_ = math.NaN
		return false
	}
}
