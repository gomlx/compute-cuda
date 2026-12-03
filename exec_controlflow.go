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

func (e *Executable) execCallInContext(node *irNode, argBufs []*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) ([]*Buffer, error) {
	p := node.data.(callParams)
	cf, ok := e.compiledMap[p.target]
	if !ok {
		return nil, errors.Errorf("backend %q: Call target %q not compiled", BackendName, p.target.name)
	}
	return e.execFuncInContext(cf, argBufs, nil, nil, deviceNum, stream)
}

func (e *Executable) execIfInContext(node *irNode, predBuf *Buffer, capBufs [][]*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) ([]*Buffer, error) {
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
	return e.execFuncInContext(cf, nil, nil, caps, deviceNum, stream)
}

func (e *Executable) execWhileInContext(node *irNode, initBufs []*Buffer, initOwned []bool, capBufs [][]*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) ([]*Buffer, error) {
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

	for {
		condOuts, err := e.execFuncInContext(condCF, state, nil, condCaps, deviceNum, stream)
		if err != nil {
			freeOwnedState(nil)
			return nil, err
		}
		keepGoing, err := e.readScalarBoolInContext(condOuts[0], stream)
		_ = condOuts[0].finalizeOnStreamInContextLocked(stream)
		if err != nil {
			freeOwnedState(nil)
			return nil, err
		}
		if !keepGoing {
			// Return owned copies for any state entries that are still borrowed.
			for i, b := range state {
				if !stateOwned[i] {
					cp, err := e.backend.copyBufferInContextLocked(b, deviceNum)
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

		nextState, err := e.execFuncInContext(bodyCF, state, donate, bodyCaps, deviceNum, stream, consumedDonate)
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
