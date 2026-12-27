// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"runtime"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// launchScaleColsInContext computes:
//   - scaleByRow == false ([rows, cols]): dst[r, c] = src[r, c] * scale[c]
//   - scaleByRow == true  ([rows, cols]): dst[r, c] = src[r, c] * scale[r]
func (e *Executable) launchScaleColsInContext(
	src, scale, dst *Buffer,
	rows, cols int,
	scaleByRow bool,
	stream driver.Stream,
) error {
	total := uint64(rows) * uint64(cols)
	if total == 0 {
		return nil
	}
	srcPtr, err := src.devicePtrLocked()
	if err != nil {
		return err
	}
	scalePtr, err := scale.devicePtrLocked()
	if err != nil {
		return err
	}
	dstPtr, err := dst.devicePtrLocked()
	if err != nil {
		return err
	}
	suffix, ok := ptx.DTypeSuffix(dst.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedDense colScale dtype %s", BackendName, dst.shape.DType)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_scale_cols_"+suffix)
	if err != nil {
		return err
	}
	var byRow uint32
	if scaleByRow {
		byRow = 1
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(srcPtr))
	ka.PushUint64(uint64(scalePtr))
	ka.PushUint64(uint64(dstPtr))
	ka.PushUint64(uint64(rows))
	ka.PushUint64(uint64(cols))
	ka.PushUint32(byRow)
	grid := cappedGrid((total + uint64(ptx.DefaultBlockSize) - 1) / uint64(ptx.DefaultBlockSize))
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// launchScaleResInContext applies in-place:
//
//	out[m, n] = out[m, n] * scale[n] + (res != nil ? res[m, n] : 0)
func (e *Executable) launchScaleResInContext(
	out, scale, res *Buffer,
	M, N int,
	stream driver.Stream,
) error {
	total := uint64(M) * uint64(N)
	if total == 0 {
		return nil
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	scalePtr, err := scale.devicePtrLocked()
	if err != nil {
		return err
	}
	var resPtr driver.DevicePtr
	var hasRes uint32
	if res != nil {
		resPtr, err = res.devicePtrLocked()
		if err != nil {
			return err
		}
		hasRes = 1
	}

	if out.shape.DType == dtypes.Float32 && N%4 == 0 && total/4 <= 0xFFFFFFFF &&
		uint64(outPtr)%16 == 0 && uint64(scalePtr)%16 == 0 && (hasRes == 0 || uint64(resPtr)%16 == 0) {
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_scale_res_vec4_f32")
		if err != nil {
			return err
		}
		totalVec4 := uint32(total / 4)
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(uint64(scalePtr))
		ka.PushUint64(uint64(resPtr))
		ka.PushUint32(totalVec4)
		ka.PushUint32(uint32(N / 4))
		ka.PushUint32(hasRes)
		err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(uint64(totalVec4), ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}
	if (out.shape.DType == dtypes.Float16 || out.shape.DType == dtypes.BFloat16) && N%8 == 0 && total/8 <= 0xFFFFFFFF &&
		uint64(outPtr)%16 == 0 && uint64(scalePtr)%16 == 0 && (hasRes == 0 || uint64(resPtr)%16 == 0) {
		kname := "fused_scale_res_vec8_f16"
		if out.shape.DType == dtypes.BFloat16 {
			kname = "fused_scale_res_vec8_bf16"
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
		if err != nil {
			return err
		}
		totalVec8 := uint32(total / 8)
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(uint64(scalePtr))
		ka.PushUint64(uint64(resPtr))
		ka.PushUint32(totalVec8)
		ka.PushUint32(uint32(N / 8))
		ka.PushUint32(hasRes)
		err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(uint64(totalVec8), ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedDense scale/res dtype %s", BackendName, out.shape.DType)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_scale_res_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(scalePtr))
	ka.PushUint64(uint64(resPtr))
	ka.PushUint64(uint64(M))
	ka.PushUint64(uint64(N))
	ka.PushUint32(hasRes)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// colScaleSafeForFP16FoldInContext verifies that a compile-time constant Float16 colScale vector
// has finite values bounded in magnitude so pre-folding W' = W * colScale cannot overflow FP16.
func colScaleSafeForFP16FoldInContext(b *Backend, scaleBuf *Buffer, stream driver.Stream) bool {
	if scaleBuf.shape.DType != dtypes.Float16 {
		return true
	}
	n := scaleBuf.shape.Size()
	if n <= 0 || n > 65536 {
		return false
	}
	ptr, err := scaleBuf.devicePtrLocked()
	if err != nil {
		return false
	}
	host := make([]float16.Float16, n)
	if err := b.api.MemcpyDtoHAsync(unsafe.Pointer(unsafe.SliceData(host)), ptr, uintptr(n*2), stream); err != nil {
		return false
	}
	if err := b.api.StreamSynchronize(stream); err != nil {
		return false
	}
	runtime.KeepAlive(host)
	for _, h := range host {
		v := float64(h.Float32())
		if math.IsNaN(v) || math.IsInf(v, 0) || math.Abs(v) > 16.0 {
			return false
		}
	}
	return true
}

// preFoldScaledDenseLocked pre-multiplies compile-time constant weights and biases by fused
// trailing-channel scales (e.g. ConvNeXt LayerScale gamma, Dory2.0 AdaLN gamma * scale)
// once at Compile() time so runtime ops execute with zero extra launches or VRAM traffic.
func (e *Executable) preFoldScaledDenseLocked(cf *compiledFunc, deviceNum compute.DeviceNum) {
	hasWork := false
	wUses := make(map[int]int)
	for step, node := range cf.nodes {
		if !cf.live[step] {
			continue
		}
		if node.opType == compute.OpTypeFusedDense {
			if len(node.inputs) >= 2 {
				wUses[node.inputs[1].id]++
			}
			if p, ok := node.data.(fusedDenseParams); ok && p.HasColScale {
				hasWork = true
			}
		} else if node.opType == compute.OpTypeFusedQuantizedDense {
			if p, ok := node.data.(fusedQuantizedDenseParams); ok && p.colScaleIdx >= 0 {
				hasWork = true
			}
		} else if node.opType == compute.OpTypeFusedLayerNorm {
			if p, ok := node.data.(fusedLayerNormParams); ok && p.HasGamma && p.HasGammaScale {
				hasWork = true
			}
		}
	}
	if !hasWork {
		return
	}

	b := e.backend
	lane := b.acquireExecLane()
	defer b.releaseExecLane(lane)

	const (
		maxSinglePreFoldWeightBytes int64 = 8 << 20  // 8 MiB per weight matrix
		maxTotalPreFoldWeightBytes  int64 = 64 << 20 // 64 MiB total per executable
	)
	var totalPreFoldBytes int64

	_ = b.devCtx.WithContext(func() error {
		stream := lane.stream
		needSync := false
		for step, node := range cf.nodes {
			if !cf.live[step] {
				continue
			}
			switch node.opType {
			case compute.OpTypeFusedLayerNorm:
				p, ok := node.data.(fusedLayerNormParams)
				if !ok || !p.HasGamma || !p.HasGammaScale || len(node.inputs) < 3 {
					continue
				}
				gammaBuf := cf.constBufs[node.inputs[1].id]
				scaleBuf := cf.constBufs[node.inputs[2].id]
				if gammaBuf == nil || scaleBuf == nil {
					continue
				}
				normSize := gammaBuf.shape.Size()
				if normSize <= 0 || scaleBuf.shape.Size() != normSize {
					continue
				}
				gDT := gammaBuf.shape.DType
				gShape := shapes.Make(gDT, normSize)
				g1D, err := gammaBuf.aliasWithShapeLocked(gShape)
				if err != nil {
					continue
				}
				sShape := shapes.Make(scaleBuf.shape.DType, normSize)
				s1D, err := scaleBuf.aliasWithShapeLocked(sShape)
				if err != nil {
					_ = g1D.finalizeOnStreamInContextLocked(stream)
					continue
				}
				var sConv *Buffer
				sWork := s1D
				if scaleBuf.shape.DType != gDT {
					sConv, err = b.newExecBufferOnStreamInContextLocked(deviceNum, gShape, stream)
					if err != nil {
						_ = g1D.finalizeOnStreamInContextLocked(stream)
						_ = s1D.finalizeOnStreamInContextLocked(stream)
						continue
					}
					if err := e.execConvertDTypeInContext(s1D, sConv, stream); err != nil {
						_ = sConv.finalizeOnStreamInContextLocked(stream)
						_ = g1D.finalizeOnStreamInContextLocked(stream)
						_ = s1D.finalizeOnStreamInContextLocked(stream)
						continue
					}
					sWork = sConv
				}
				gEff, err := b.newDeviceBufferOnStreamInContextLocked(deviceNum, gShape, stream)
				if err != nil {
					if sConv != nil {
						_ = sConv.finalizeOnStreamInContextLocked(stream)
					}
					_ = g1D.finalizeOnStreamInContextLocked(stream)
					_ = s1D.finalizeOnStreamInContextLocked(stream)
					continue
				}
				if err := e.execBinaryInContext(compute.OpTypeMul, g1D, sWork, gEff, stream); err != nil {
					_ = gEff.finalizeOnStreamInContextLocked(stream)
					if sConv != nil {
						_ = sConv.finalizeOnStreamInContextLocked(stream)
					}
					_ = g1D.finalizeOnStreamInContextLocked(stream)
					_ = s1D.finalizeOnStreamInContextLocked(stream)
					continue
				}
				if sConv != nil {
					_ = sConv.finalizeOnStreamInContextLocked(stream)
				}
				_ = g1D.finalizeOnStreamInContextLocked(stream)
				_ = s1D.finalizeOnStreamInContextLocked(stream)
				gEff.promoteToTrackedLocked()
				if cf.scaledNormGamma == nil {
					cf.scaledNormGamma = make(map[int]*Buffer)
				}
				cf.scaledNormGamma[node.id] = gEff
				needSync = true

			case compute.OpTypeFusedDense:
				p, ok := node.data.(fusedDenseParams)
				if !ok || !p.HasColScale || len(node.inputs) < 3 {
					continue
				}
				wNode := node.inputs[1]
				if wNode.shape.IsDynamic() || wNode.shape.Rank() != 2 {
					continue
				}
				wBuf := cf.constBufs[wNode.id]
				if wBuf == nil {
					continue
				}
				// Do not duplicate large or multi-use (e.g. looped/recurrent) weights; runtime
				// fused_half_gemv_m1 (M=1) and fused_scale_res_vec* (M>1) apply colScale in-place
				// with zero extra VRAM.
				wBytes := wBuf.shape.ByteSize()
				if wUses[wNode.id] > 1 || wBytes > maxSinglePreFoldWeightBytes || totalPreFoldBytes+wBytes > maxTotalPreFoldWeightBytes {
					continue
				}
				idx := 2
				var biasBuf *Buffer
				if p.HasBias {
					biasBuf = cf.constBufs[node.inputs[idx].id]
					if biasBuf == nil {
						continue
					}
					idx++
				}
				scaleBuf := cf.constBufs[node.inputs[idx].id]
				if scaleBuf == nil || scaleBuf.shape.DType != wBuf.shape.DType {
					continue
				}
				if wBuf.shape.DType == dtypes.Float16 {
					// Without a residual add, tiny FP16 scales could underflow subnormals;
					// with a residual add, subnormal terms are << 1 ULP of the residual.
					if !p.HasResidual || !colScaleSafeForFP16FoldInContext(b, scaleBuf, stream) {
						continue
					}
				}
				rows := wBuf.shape.Dimensions[0]
				cols := wBuf.shape.Dimensions[1]
				scaleByRow := p.Options.WeightLayout == compute.DenseLayoutOutputsInput

				wScaled, err := b.newDeviceBufferOnStreamInContextLocked(deviceNum, wBuf.shape, stream)
				if err != nil {
					continue
				}
				if err := e.launchScaleColsInContext(wBuf, scaleBuf, wScaled, rows, cols, scaleByRow, stream); err != nil {
					_ = wScaled.finalizeOnStreamInContextLocked(stream)
					continue
				}
				var bScaled *Buffer
				if biasBuf != nil {
					bScaled, err = b.newDeviceBufferOnStreamInContextLocked(deviceNum, biasBuf.shape, stream)
					if err != nil {
						_ = wScaled.finalizeOnStreamInContextLocked(stream)
						continue
					}
					if err := e.launchScaleColsInContext(biasBuf, scaleBuf, bScaled, 1, biasBuf.shape.Size(), false, stream); err != nil {
						_ = wScaled.finalizeOnStreamInContextLocked(stream)
						_ = bScaled.finalizeOnStreamInContextLocked(stream)
						continue
					}
				}
				wScaled.promoteToTrackedLocked()
				if cf.scaledDenseWeights == nil {
					cf.scaledDenseWeights = make(map[int]*Buffer)
				}
				cf.scaledDenseWeights[node.id] = wScaled
				totalPreFoldBytes += wBytes
				if bScaled != nil {
					bScaled.promoteToTrackedLocked()
					if cf.scaledDenseBias == nil {
						cf.scaledDenseBias = make(map[int]*Buffer)
					}
					cf.scaledDenseBias[node.id] = bScaled
				}
				needSync = true

			case compute.OpTypeFusedQuantizedDense:
				p, ok := node.data.(fusedQuantizedDenseParams)
				if !ok || p.colScaleIdx < 0 || p.colScaleIdx >= len(node.inputs) {
					continue
				}
				scaleBuf := cf.constBufs[node.inputs[p.colScaleIdx].id]
				if scaleBuf == nil {
					continue
				}
				// Check FP16 safety when output/work dtype is Float16.
				outDT := node.shape.DType
				if outDT == dtypes.Float16 {
					if p.residualIdx < 0 || !colScaleSafeForFP16FoldInContext(b, scaleBuf, stream) {
						continue
					}
				}
				if cf.quantColScaleSafe == nil {
					cf.quantColScaleSafe = make(map[int]bool)
				}
				cf.quantColScaleSafe[node.id] = true

				if p.biasIdx >= 0 && p.biasIdx < len(node.inputs) {
					biasBuf := cf.constBufs[node.inputs[p.biasIdx].id]
					if biasBuf != nil && biasBuf.shape.DType == scaleBuf.shape.DType {
						bScaled, err := b.newDeviceBufferOnStreamInContextLocked(deviceNum, biasBuf.shape, stream)
						if err == nil {
							if err := e.launchScaleColsInContext(biasBuf, scaleBuf, bScaled, 1, biasBuf.shape.Size(), false, stream); err == nil {
								bScaled.promoteToTrackedLocked()
								if cf.scaledDenseBias == nil {
									cf.scaledDenseBias = make(map[int]*Buffer)
								}
								cf.scaledDenseBias[node.id] = bScaled
								needSync = true
							} else {
								_ = bScaled.finalizeOnStreamInContextLocked(stream)
							}
						}
					}
				}
			}
		}
		if needSync {
			return b.api.StreamSynchronize(stream)
		}
		return nil
	})
}
