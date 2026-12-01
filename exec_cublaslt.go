// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/cublas"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
)

const maxCachedLtPlans = 512

func cublasLtEpilogue(hasBias bool, act compute.ActivationType) (cublas.LtEpilogue, bool) {
	switch act {
	case compute.ActivationNone:
		if hasBias {
			return cublas.LtEpilogueBias, true
		}
		return cublas.LtEpilogueDefault, false
	case compute.ActivationRelu:
		if hasBias {
			return cublas.LtEpilogueReluBias, true
		}
		return cublas.LtEpilogueRelu, true
	case compute.ActivationGeluApproximate:
		if hasBias {
			return cublas.LtEpilogueGeluBias, true
		}
		return cublas.LtEpilogueGelu, true
	default:
		return cublas.LtEpilogueDefault, false
	}
}

// tryExecCuBLASLtGemmEpilogueInContext attempts to execute row-major
//
//	out[M, N] = act(op(lhs)[M, K] @ op(rhs)[K, N] + bias[N])
//
// in a single fused cuBLASLt Tensor Core call. Returns (true, nil) if executed via cuBLASLt,
// (false, nil) if unsupported (caller should fall back to cublasGemmEx + fused_bias_act),
// or (false, err) on runtime error.
func (e *Executable) tryExecCuBLASLtGemmEpilogueInContext(
	lhs, rhs, out, bias *Buffer,
	M, N, K int,
	lhsTrans, rhsTrans bool,
	accDT dtypes.DType,
	act compute.ActivationType,
	stream driver.Stream,
) (bool, error) {
	if M <= 0 || N <= 0 || K <= 0 {
		return false, nil
	}
	epilogue, ok := cublasLtEpilogue(bias != nil, act)
	if !ok {
		return false, nil
	}
	inDT := lhs.shape.DType
	outDT := out.shape.DType
	if rhs.shape.DType != inDT {
		return false, nil
	}
	if inDT == dtypes.BFloat16 && !e.backend.devCtx.Info().SupportsNativeBF16() {
		return false, nil
	}
	// cuBLASLt epilogues target F32/TF32/F16/BF16.
	if inDT != dtypes.Float32 && inDT != dtypes.Float16 && inDT != dtypes.BFloat16 {
		return false, nil
	}
	aType, okA := dtypeToCuBLAS(inDT)
	dType, okD := dtypeToCuBLAS(outDT)
	if !okA || !okD {
		return false, nil
	}
	biasType := dType
	if bias != nil {
		var okB bool
		biasType, okB = dtypeToCuBLAS(bias.shape.DType)
		if !okB {
			return false, nil
		}
	}

	var computeType cublas.ComputeType
	switch accDT {
	case dtypes.Float32:
		if inDT == dtypes.Float32 && e.backend.cfg.tf32 && e.backend.devCtx.Info().SupportsNativeBF16() {
			computeType = cublas.Compute32FFastTF32
		} else {
			computeType = cublas.Compute32F
		}
	case dtypes.Float16:
		computeType = cublas.Compute16F
	default:
		return false, nil
	}

	lhsPtr, err := lhs.devicePtrLocked()
	if err != nil {
		return false, err
	}
	rhsPtr, err := rhs.devicePtrLocked()
	if err != nil {
		return false, err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return false, err
	}
	var biasPtr driver.DevicePtr
	if bias != nil {
		biasPtr, err = bias.devicePtrLocked()
		if err != nil {
			return false, err
		}
	}
	if uint64(lhsPtr)%16 != 0 || uint64(rhsPtr)%16 != 0 || uint64(outPtr)%16 != 0 || uint64(biasPtr)%16 != 0 {
		return false, nil
	}

	// Row-major C[M,N] = op(lhs)[M,K] @ op(rhs)[K,N] => col-major D[N,M] = op(rhs)^T[N,K] @ op(lhs)^T[K,M].
	opA := cublas.OpN
	if rhsTrans {
		opA = cublas.OpT
	}
	opB := cublas.OpN
	if lhsTrans {
		opB = cublas.OpT
	}

	key := cublas.LtPlanKey{
		M:           int32(N),
		N:           int32(M),
		K:           int32(K),
		TransA:      opA,
		TransB:      opB,
		AType:       aType,
		BType:       aType,
		DType:       dType,
		BiasType:    biasType,
		ComputeType: computeType,
		Epilogue:    epilogue,
	}

	lane := e.backend.laneForStream(stream)
	ltAPI, ltHandle, ws, wsSize := lane.initCuBLASLtInContext()
	if ltAPI == nil {
		return false, nil
	}

	plan, cached := lane.cublasLtPlans[key]
	if !cached {
		var planErr error
		plan, planErr = ltAPI.CreatePlan(ltHandle, key, wsSize)
		if planErr != nil {
			// Treat descriptor/heuristic incompatibility as unsupported so caller falls back cleanly.
			plan = nil
		}
		if len(lane.cublasLtPlans) >= maxCachedLtPlans {
			for k, old := range lane.cublasLtPlans {
				if old != nil {
					ltAPI.DestroyPlan(old)
				}
				delete(lane.cublasLtPlans, k)
				break
			}
		}
		lane.cublasLtPlans[key] = plan
	}
	if plan == nil {
		return false, nil
	}

	alpha := float32(1.0)
	beta := float32(0.0)
	if err := ltAPI.ExecutePlan(
		ltHandle, plan,
		unsafe.Pointer(&alpha), unsafe.Pointer(&beta),
		rhsPtr, lhsPtr, outPtr, biasPtr,
		ws, wsSize,
		stream,
	); err != nil {
		return false, err
	}
	return true, nil
}
