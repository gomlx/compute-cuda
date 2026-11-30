// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/xsync"
	"github.com/pkg/errors"
)

// Executable represents a compiled CUDA computation ready to run.
type Executable struct {
	backend      *Backend
	name         string
	nodes        []*irNode
	constBufs    map[int]*Buffer // constant node ID -> VRAM buffer owned by this Executable
	inputNames   []string
	inputShapes  []shapes.Shape
	outputIDs    []int
	outputShapes []shapes.Shape
	lastUse      []int
	isOutput     []bool

	lifecycle   xsync.Lifecycle
	trackHandle *xsync.WeakHandle[Executable]
}

var _ compute.Executable = (*Executable)(nil)

// Finalize releases resources associated with this executable.
// Finalize is goroutine-safe, idempotent, and safe to call after Backend.Finalize().
func (e *Executable) Finalize() {
	if e == nil {
		return
	}
	e.lifecycle.Finalize(func() {
		if e.trackHandle != nil {
			e.trackHandle.Untrack()
			e.trackHandle = nil
		}
		for id, cb := range e.constBufs {
			_ = cb.Finalize()
			delete(e.constBufs, id)
		}
		e.constBufs = nil
	})
}

// Inputs returns the parameter names and shapes in order of creation.
func (e *Executable) Inputs() ([]string, []shapes.Shape) {
	return e.inputNames, e.inputShapes
}

// Outputs returns the output shapes in order passed to Function.Return.
func (e *Executable) Outputs() []shapes.Shape {
	return e.outputShapes
}

// Execute runs the compiled computation on the GPU.
func (e *Executable) Execute(inputs []compute.Buffer, donate []bool, defaultDevice compute.DeviceNum) ([]compute.Buffer, error) {
	if !e.backend.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Executable.Execute(%q)", BackendName, e.name)
	}
	defer e.backend.lifecycle.Leave()
	if !e.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Executable %q is finalized", BackendName, e.name)
	}
	defer e.lifecycle.Leave()

	// Helper to finalize all donated input buffers even if validation or execution fails
	// (required by compute.Executable contract).
	finalizeDonated := func(consumed []bool) {
		for i, in := range inputs {
			if i < len(donate) && donate[i] && (consumed == nil || !consumed[i]) {
				if buf, ok := in.(*Buffer); ok && buf != nil {
					_ = buf.finalizeLocked()
				}
			}
		}
	}

	if len(inputs) != len(e.inputShapes) {
		finalizeDonated(nil)
		return nil, errors.Errorf("backend %q: Executable %q expected %d inputs, got %d",
			BackendName, e.name, len(e.inputShapes), len(inputs))
	}

	cudaInputs := make([]*Buffer, len(inputs))
	for i, in := range inputs {
		buf, ok := in.(*Buffer)
		if !ok || buf == nil {
			finalizeDonated(nil)
			return nil, errors.Errorf("backend %q: Executable %q input %d is not a CUDA buffer (%T)", BackendName, e.name, i, in)
		}
		if buf.backend != e.backend {
			finalizeDonated(nil)
			return nil, errors.Errorf("backend %q: Executable %q input %d belongs to a different backend", BackendName, e.name, i)
		}
		if _, err := buf.devicePtrLocked(); err != nil {
			finalizeDonated(nil)
			return nil, errors.Wrapf(err, "backend %q: Executable %q input %d", BackendName, e.name, i)
		}
		if !buf.shape.Equal(e.inputShapes[i]) {
			finalizeDonated(nil)
			return nil, errors.Errorf("backend %q: Executable %q input %d (%q) shape mismatch: got %s, want %s",
				BackendName, e.name, i, e.inputNames[i], buf.shape, e.inputShapes[i])
		}
		cudaInputs[i] = buf
	}

	b := e.backend
	deviceNum := compute.DeviceNum(b.cfg.deviceOrdinal)
	nodeBufs := make([]*Buffer, len(e.nodes))
	// owned[id] is true if nodeBufs[id] was allocated during this Execute() (not a borrowed input).
	owned := make([]bool, len(e.nodes))
	consumedDonate := make([]bool, len(inputs))

	cleanupOnErr := func() {
		for id, buf := range nodeBufs {
			if buf != nil && owned[id] {
				_ = buf.finalizeLocked()
				nodeBufs[id] = nil
			}
		}
		finalizeDonated(consumedDonate)
	}

	// tryReuseInputLocked checks if any operand of node is a dead owned intermediate or a
	// donated input buffer with identical shape that can be overwritten in-place.
	tryReuseInputLocked := func(step int, node *irNode, candidates ...*irNode) *Buffer {
		for _, in := range candidates {
			if e.lastUse[in.id] != step || !in.shape.Equal(node.shape) {
				continue
			}
			// Reuse a dead owned intermediate buffer in-place.
			if owned[in.id] && !e.isOutput[in.id] && nodeBufs[in.id] != nil {
				reused := nodeBufs[in.id]
				nodeBufs[in.id] = nil
				owned[in.id] = false
				return reused
			}
			// Reuse a donated input parameter buffer in-place (zero VRAM alloc/free!).
			if in.opType == compute.OpTypeParameter && !e.isOutput[in.id] {
				pIdx := in.paramIdx
				if pIdx < len(donate) && donate[pIdx] && !consumedDonate[pIdx] {
					adopted, err := cudaInputs[pIdx].adoptStorageLocked()
					if err == nil {
						consumedDonate[pIdx] = true
						nodeBufs[in.id] = adopted
						return adopted
					}
				}
			}
		}
		return nil
	}

	// Execute the entire graph inside a single OS-thread-pinned WithContext call.
	execErr := b.devCtx.WithContext(func() error {
		stream := b.devCtx.ComputeStream()

		for step, node := range e.nodes {
			if node.parentNode != nil {
				// Projection node already populated by its multi-output parent node.
				continue
			}
			switch {
			case node.opType == compute.OpTypeParameter:
				nodeBufs[node.id] = cudaInputs[node.paramIdx]
				owned[node.id] = false

			case node.opType == compute.OpTypeConstant:
				nodeBufs[node.id] = e.constBufs[node.id]
				owned[node.id] = false

			case isUnaryElementwiseOp(node.opType):
				var outBuf *Buffer
				if node.inputs[0].shape.DType == node.shape.DType {
					outBuf = tryReuseInputLocked(step, node, node.inputs[0])
				}
				inBuf := nodeBufs[node.inputs[0].id]
				if outBuf == nil {
					var err error
					outBuf, err = b.newDeviceBufferLocked(deviceNum, node.shape)
					if err != nil {
						return err
					}
				}
				if inBuf == nil {
					inBuf = outBuf
				}
				if err := e.execUnaryInContext(node.opType, inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case isBinaryElementwiseOp(node.opType):
				var outBuf *Buffer
				if node.inputs[0].shape.EqualDimensions(node.inputs[1].shape) && node.inputs[0].shape.DType == node.shape.DType {
					outBuf = tryReuseInputLocked(step, node, node.inputs[0], node.inputs[1])
				}
				lhsBuf := nodeBufs[node.inputs[0].id]
				rhsBuf := nodeBufs[node.inputs[1].id]
				if outBuf == nil {
					var err error
					outBuf, err = b.newDeviceBufferLocked(deviceNum, node.shape)
					if err != nil {
						return err
					}
				}
				if lhsBuf == nil {
					lhsBuf = outBuf
				}
				if rhsBuf == nil {
					rhsBuf = outBuf
				}
				if err := e.execBinaryInContext(node.opType, lhsBuf, rhsBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeWhere:
				var outBuf *Buffer
				if node.inputs[1].shape.EqualDimensions(node.shape) && node.inputs[2].shape.EqualDimensions(node.shape) && node.inputs[0].shape.EqualDimensions(node.shape) {
					outBuf = tryReuseInputLocked(step, node, node.inputs[1], node.inputs[2])
				}
				cBuf := nodeBufs[node.inputs[0].id]
				tBuf := nodeBufs[node.inputs[1].id]
				fBuf := nodeBufs[node.inputs[2].id]
				if outBuf == nil {
					var err error
					outBuf, err = b.newDeviceBufferLocked(deviceNum, node.shape)
					if err != nil {
						return err
					}
				}
				if tBuf == nil {
					tBuf = outBuf
				}
				if fBuf == nil {
					fBuf = outBuf
				}
				if err := e.execWhereInContext(cBuf, tBuf, fBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeClamp:
				var outBuf *Buffer
				if node.inputs[0].shape.EqualDimensions(node.shape) && node.inputs[1].shape.EqualDimensions(node.shape) && node.inputs[2].shape.EqualDimensions(node.shape) {
					outBuf = tryReuseInputLocked(step, node, node.inputs[1], node.inputs[0], node.inputs[2])
				}
				minBuf := nodeBufs[node.inputs[0].id]
				xBuf := nodeBufs[node.inputs[1].id]
				maxBuf := nodeBufs[node.inputs[2].id]
				if outBuf == nil {
					var err error
					outBuf, err = b.newDeviceBufferLocked(deviceNum, node.shape)
					if err != nil {
						return err
					}
				}
				if minBuf == nil {
					minBuf = outBuf
				}
				if xBuf == nil {
					xBuf = outBuf
				}
				if maxBuf == nil {
					maxBuf = outBuf
				}
				if err := e.execClampInContext(minBuf, xBuf, maxBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeConvertDType:
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execConvertDTypeInContext(inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeBitcast || node.opType == compute.OpTypeReshape ||
				node.opType == compute.OpTypeIdentity ||
				node.opType == compute.OpTypeOptimizationBarrier || node.opType == compute.OpTypeSchedulingBarrier:
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execCopyBytesInContext(inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeTranspose:
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execTransposeInContext(node, inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeBroadcastInDim:
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execBroadcastInDimInContext(node, inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeSlice:
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execSliceInContext(node, inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeReverse:
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execReverseInContext(node, inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeConcatenate:
				inBufs := make([]*Buffer, len(node.inputs))
				for i, in := range node.inputs {
					inBufs[i] = nodeBufs[in.id]
				}
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execConcatenateInContext(node, inBufs, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypePad:
				inBuf := nodeBufs[node.inputs[0].id]
				fillBuf := nodeBufs[node.inputs[1].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execPadInContext(node, inBuf, fillBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeIota:
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execIotaInContext(node, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeGather:
				opBuf := nodeBufs[node.inputs[0].id]
				idxBuf := nodeBufs[node.inputs[1].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execGatherInContext(node, opBuf, idxBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeScatterSum || node.opType == compute.OpTypeScatterMax || node.opType == compute.OpTypeScatterMin:
				outBuf := tryReuseInputLocked(step, node, node.inputs[0])
				opBuf := nodeBufs[node.inputs[0].id]
				idxBuf := nodeBufs[node.inputs[1].id]
				updBuf := nodeBufs[node.inputs[2].id]
				if outBuf == nil {
					var err error
					outBuf, err = b.newDeviceBufferLocked(deviceNum, node.shape)
					if err != nil {
						return err
					}
				}
				if opBuf == nil {
					opBuf = outBuf
				}
				if err := e.execScatterInContext(node, opBuf, idxBuf, updBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeDynamicSlice:
				opBuf := nodeBufs[node.inputs[0].id]
				startBufs := make([]*Buffer, len(node.inputs)-1)
				for i := range startBufs {
					startBufs[i] = nodeBufs[node.inputs[1+i].id]
				}
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execDynamicSliceInContext(node, opBuf, startBufs, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeDynamicUpdateSlice:
				outBuf := tryReuseInputLocked(step, node, node.inputs[0])
				opBuf := nodeBufs[node.inputs[0].id]
				updBuf := nodeBufs[node.inputs[1].id]
				startBufs := make([]*Buffer, len(node.inputs)-2)
				for i := range startBufs {
					startBufs[i] = nodeBufs[node.inputs[2+i].id]
				}
				if outBuf == nil {
					var err error
					outBuf, err = b.newDeviceBufferLocked(deviceNum, node.shape)
					if err != nil {
						return err
					}
				}
				if opBuf == nil {
					opBuf = outBuf
				}
				if err := e.execDynamicUpdateSliceInContext(opBuf, updBuf, startBufs, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case isReduceOp(node.opType):
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execReduceInContext(node, inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeArgMinMax:
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execArgMinMaxInContext(node, inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeCumSum || node.opType == compute.OpTypeCumMax:
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execScanInContext(node, inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeRNGBitGenerator:
				inStateBuf := nodeBufs[node.inputs[0].id]
				outStateProj := node.multiOutputs[0]
				valuesProj := node.multiOutputs[1]
				outStateBuf, err := b.newDeviceBufferLocked(deviceNum, outStateProj.shape)
				if err != nil {
					return err
				}
				valuesBuf, err := b.newDeviceBufferLocked(deviceNum, valuesProj.shape)
				if err != nil {
					_ = outStateBuf.finalizeLocked()
					return err
				}
				if err := e.execRNGBitGeneratorInContext(node, inStateBuf, outStateBuf, valuesBuf, stream); err != nil {
					_ = outStateBuf.finalizeLocked()
					_ = valuesBuf.finalizeLocked()
					return err
				}
				outBufs := []*Buffer{outStateBuf, valuesBuf}
				for i, proj := range node.multiOutputs {
					if !e.isOutput[proj.id] && e.lastUse[proj.id] < 0 {
						_ = outBufs[i].finalizeLocked()
						continue
					}
					nodeBufs[proj.id] = outBufs[i]
					owned[proj.id] = true
				}

			case node.opType == compute.OpTypeDotGeneral:
				lhsBuf := nodeBufs[node.inputs[0].id]
				rhsBuf := nodeBufs[node.inputs[1].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execDotGeneralInContext(node, lhsBuf, rhsBuf, outBuf, deviceNum, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeConvGeneral:
				inBuf := nodeBufs[node.inputs[0].id]
				kBuf := nodeBufs[node.inputs[1].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execConvGeneralInContext(node, inBuf, kBuf, outBuf, deviceNum, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeReduceWindow:
				inBuf := nodeBufs[node.inputs[0].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execReduceWindowInContext(node, inBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeSelectAndScatterMax || node.opType == compute.OpTypeSelectAndScatterMin:
				opBuf := nodeBufs[node.inputs[0].id]
				srcBuf := nodeBufs[node.inputs[1].id]
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execSelectAndScatterInContext(node, opBuf, srcBuf, outBuf, stream); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeBatchNormForInference:
				outBuf, err := b.newDeviceBufferLocked(deviceNum, node.shape)
				if err != nil {
					return err
				}
				if err := e.execBatchNormInferInContext(
					node,
					nodeBufs[node.inputs[0].id],
					nodeBufs[node.inputs[1].id],
					nodeBufs[node.inputs[2].id],
					nodeBufs[node.inputs[3].id],
					nodeBufs[node.inputs[4].id],
					outBuf, stream,
				); err != nil {
					_ = outBuf.finalizeLocked()
					return err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true

			case node.opType == compute.OpTypeBatchNormForTraining:
				outNorm, err := b.newDeviceBufferLocked(deviceNum, node.multiOutputs[0].shape)
				if err != nil {
					return err
				}
				outMean, err := b.newDeviceBufferLocked(deviceNum, node.multiOutputs[1].shape)
				if err != nil {
					_ = outNorm.finalizeLocked()
					return err
				}
				outVar, err := b.newDeviceBufferLocked(deviceNum, node.multiOutputs[2].shape)
				if err != nil {
					_ = outNorm.finalizeLocked()
					_ = outMean.finalizeLocked()
					return err
				}
				if err := e.execBatchNormTrainInContext(
					node,
					nodeBufs[node.inputs[0].id],
					nodeBufs[node.inputs[1].id],
					nodeBufs[node.inputs[2].id],
					outNorm, outMean, outVar, stream,
				); err != nil {
					_ = outNorm.finalizeLocked()
					_ = outMean.finalizeLocked()
					_ = outVar.finalizeLocked()
					return err
				}
				outBufs := []*Buffer{outNorm, outMean, outVar}
				for i, proj := range node.multiOutputs {
					if !e.isOutput[proj.id] && e.lastUse[proj.id] < 0 {
						_ = outBufs[i].finalizeLocked()
						continue
					}
					nodeBufs[proj.id] = outBufs[i]
					owned[proj.id] = true
				}

			case node.opType == compute.OpTypeBatchNormGradient:
				gradX, err := b.newDeviceBufferLocked(deviceNum, node.multiOutputs[0].shape)
				if err != nil {
					return err
				}
				gradScale, err := b.newDeviceBufferLocked(deviceNum, node.multiOutputs[1].shape)
				if err != nil {
					_ = gradX.finalizeLocked()
					return err
				}
				gradOffset, err := b.newDeviceBufferLocked(deviceNum, node.multiOutputs[2].shape)
				if err != nil {
					_ = gradX.finalizeLocked()
					_ = gradScale.finalizeLocked()
					return err
				}
				if err := e.execBatchNormGradInContext(
					node,
					nodeBufs[node.inputs[0].id],
					nodeBufs[node.inputs[1].id],
					nodeBufs[node.inputs[2].id],
					nodeBufs[node.inputs[3].id],
					nodeBufs[node.inputs[4].id],
					gradX, gradScale, gradOffset, stream,
				); err != nil {
					_ = gradX.finalizeLocked()
					_ = gradScale.finalizeLocked()
					_ = gradOffset.finalizeLocked()
					return err
				}
				outBufs := []*Buffer{gradX, gradScale, gradOffset}
				for i, proj := range node.multiOutputs {
					if !e.isOutput[proj.id] && e.lastUse[proj.id] < 0 {
						_ = outBufs[i].finalizeLocked()
						continue
					}
					nodeBufs[proj.id] = outBufs[i]
					owned[proj.id] = true
				}

			default:
				return errors.Wrapf(compute.ErrNotImplemented, "backend %q: Executable.Execute op %s", BackendName, node.opType)
			}

			// Eagerly release intermediate buffers whose last consumer was this step.
			for _, in := range node.inputs {
				if owned[in.id] && !e.isOutput[in.id] && e.lastUse[in.id] == step && nodeBufs[in.id] != nil {
					_ = nodeBufs[in.id].finalizeLocked()
					nodeBufs[in.id] = nil
				}
			}
		}

		return b.api.StreamSynchronize(stream)
	})
	if execErr != nil {
		cleanupOnErr()
		return nil, execErr
	}

	// Assemble output buffers; if an output directly aliases a non-donated input parameter,
	// return an independent copy so caller finalizing input does not invalidate output.
	outputs := make([]compute.Buffer, len(e.outputIDs))
	usedAsOutput := make(map[int]bool, len(e.outputIDs))
	for i, outID := range e.outputIDs {
		buf := nodeBufs[outID]
		needsCopy := !owned[outID] || usedAsOutput[outID]
		if !owned[outID] && e.nodes[outID].opType == compute.OpTypeParameter {
			pIdx := e.nodes[outID].paramIdx
			if pIdx < len(donate) && donate[pIdx] && !consumedDonate[pIdx] && !usedAsOutput[outID] {
				adopted, err := cudaInputs[pIdx].adoptStorageLocked()
				if err != nil {
					for j := range i {
						if ob, ok := outputs[j].(*Buffer); ok {
							_ = ob.finalizeLocked()
						}
					}
					cleanupOnErr()
					return nil, err
				}
				consumedDonate[pIdx] = true
				outputs[i] = adopted
				usedAsOutput[outID] = true
				continue
			}
		}
		if needsCopy {
			copyBuf, err := b.copyBufferInContextLocked(buf, deviceNum)
			if err != nil {
				for j := range i {
					if ob, ok := outputs[j].(*Buffer); ok {
						_ = ob.finalizeLocked()
					}
				}
				cleanupOnErr()
				return nil, err
			}
			outputs[i] = copyBuf
		} else {
			outputs[i] = buf
			owned[outID] = false // ownership transferred to caller
		}
		usedAsOutput[outID] = true
	}

	// Free any remaining owned intermediates and finalize donated input buffers.
	for id, buf := range nodeBufs {
		if buf != nil && owned[id] {
			_ = buf.finalizeLocked()
		}
	}
	finalizeDonated(consumedDonate)

	return outputs, nil
}

func (b *Backend) copyBufferInContextLocked(src *Buffer, deviceNum compute.DeviceNum) (*Buffer, error) {
	srcPtr, err := src.devicePtrLocked()
	if err != nil {
		return nil, err
	}
	dst, err := b.newDeviceBufferLocked(deviceNum, src.shape)
	if err != nil {
		return nil, err
	}
	byteSize := uintptr(src.shape.ByteSize())
	if byteSize > 0 {
		dstPtr, err := dst.devicePtrLocked()
		if err != nil {
			_ = dst.finalizeLocked()
			return nil, err
		}
		err = b.devCtx.WithContext(func() error {
			if err := b.api.MemcpyDtoDAsync(dstPtr, srcPtr, byteSize, b.devCtx.ComputeStream()); err != nil {
				return err
			}
			return b.api.StreamSynchronize(b.devCtx.ComputeStream())
		})
		if err != nil {
			_ = dst.finalizeLocked()
			return nil, err
		}
	}
	return dst, nil
}
