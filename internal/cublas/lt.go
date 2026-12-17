// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cublas

import (
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/dynlib"
	"github.com/pkg/errors"
)

// LtHandle is an opaque cublasLtHandle_t.
type LtHandle uintptr

// LtMatmulDesc is an opaque cublasLtMatmulDesc_t.
type LtMatmulDesc uintptr

// LtMatrixLayout is an opaque cublasLtMatrixLayout_t.
type LtMatrixLayout uintptr

// LtMatmulPreference is an opaque cublasLtMatmulPreference_t.
type LtMatmulPreference uintptr

// LtMatmulAlgo matches cublasLtMatmulAlgo_t (64 bytes, 8-byte aligned).
type LtMatmulAlgo struct {
	Data [8]uint64
}

// LtMatmulHeuristicResult matches cublasLtMatmulHeuristicResult_t (96 bytes, 8-byte aligned).
type LtMatmulHeuristicResult struct {
	Algo          LtMatmulAlgo
	WorkspaceSize uintptr
	State         Status
	WavesCount    float32
	Reserved      [4]int32
}

// LtEpilogue matches cublasLtEpilogue_t.
type LtEpilogue uint32

const (
	LtEpilogueDefault  LtEpilogue = 1
	LtEpilogueRelu     LtEpilogue = 2
	LtEpilogueBias     LtEpilogue = 4
	LtEpilogueReluBias LtEpilogue = LtEpilogueRelu | LtEpilogueBias
	LtEpilogueGelu     LtEpilogue = 32
	LtEpilogueGeluBias LtEpilogue = LtEpilogueGelu | LtEpilogueBias
)

// LtMatmulDescAttr matches cublasLtMatmulDescAttributes_t.
type LtMatmulDescAttr int32

const (
	ltMatmulDescTransA       LtMatmulDescAttr = 3
	ltMatmulDescTransB       LtMatmulDescAttr = 4
	ltMatmulDescEpilogue     LtMatmulDescAttr = 7
	ltMatmulDescBiasPointer  LtMatmulDescAttr = 8
	ltMatmulDescBiasDataType LtMatmulDescAttr = 26
)

// LtMatmulPrefAttr matches cublasLtMatmulPreferenceAttributes_t.
type LtMatmulPrefAttr int32

const (
	ltMatmulPrefMaxWorkspaceBytes LtMatmulPrefAttr = 1
)

// LtAPI holds dynamically bound libcublasLt symbols.
type LtAPI struct {
	lib *dynlib.Library

	ltCreate              func(handle *LtHandle) Status
	ltDestroy             func(handle LtHandle) Status
	ltMatmulDescCreate    func(desc *LtMatmulDesc, computeType ComputeType, scaleType DataType) Status
	ltMatmulDescDestroy   func(desc LtMatmulDesc) Status
	ltMatmulDescSetAttr   func(desc LtMatmulDesc, attr LtMatmulDescAttr, buf unsafe.Pointer, sizeInBytes uintptr) Status
	ltMatrixLayoutCreate  func(layout *LtMatrixLayout, dt DataType, rows, cols uint64, ld int64) Status
	ltMatrixLayoutDestroy func(layout LtMatrixLayout) Status
	ltMatmulPrefCreate    func(pref *LtMatmulPreference) Status
	ltMatmulPrefDestroy   func(pref LtMatmulPreference) Status
	ltMatmulPrefSetAttr   func(pref LtMatmulPreference, attr LtMatmulPrefAttr, buf unsafe.Pointer, sizeInBytes uintptr) Status
	ltGetHeuristic        func(
		handle LtHandle,
		opDesc LtMatmulDesc,
		aDesc, bDesc, cDesc, dDesc LtMatrixLayout,
		pref LtMatmulPreference,
		requestedAlgoCount int32,
		results *LtMatmulHeuristicResult,
		returnAlgoCount *int32,
	) Status
	ltMatmul func(
		handle LtHandle,
		computeDesc LtMatmulDesc,
		alpha unsafe.Pointer,
		A driver.DevicePtr, aDesc LtMatrixLayout,
		B driver.DevicePtr, bDesc LtMatrixLayout,
		beta unsafe.Pointer,
		C driver.DevicePtr, cDesc LtMatrixLayout,
		D driver.DevicePtr, dDesc LtMatrixLayout,
		algo *LtMatmulAlgo,
		workspace driver.DevicePtr,
		workspaceSizeInBytes uintptr,
		stream driver.Stream,
	) Status
}

var (
	ltLoadOnce  sync.Once
	ltLoadedAPI *LtAPI
	ltLoadErr   error
)

func cublasLtSearchConfig() dynlib.SearchConfig {
	if runtime.GOOS == "windows" {
		stdDirs := []string{}
		if pf := os.Getenv("ProgramFiles"); pf != "" {
			stdDirs = append(stdDirs, filepath.Join(pf, "NVIDIA GPU Computing Toolkit", "CUDA", "v*", "bin"))
		}
		return dynlib.SearchConfig{
			DisplayName:     "cuBLASLt library",
			LibNames:        []string{"cublasLt64_13.dll", "cublasLt64_12.dll", "cublasLt64_11.dll"},
			OverrideEnvVars: []string{"GOMLX_CUDA_LIB_DIR"},
			LinkerEnvVars:   []string{"PATH"},
			RootEnvVars:     []string{"CUDA_PATH", "CUDA_HOME", "CUDA_ROOT", "CONDA_PREFIX", "VIRTUAL_ENV"},
			RootSubdirs:     []string{"bin", `lib\x64`, `Library\bin`},
			StandardDirs:    stdDirs,
			Hint:            "Install the NVIDIA CUDA Toolkit (11/12/13) with cublasLt.",
		}
	}
	targetArch := dynlib.LinuxTargetArch()
	return dynlib.SearchConfig{
		DisplayName:     "cuBLASLt library",
		LibNames:        []string{"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so.11", "libcublasLt.so"},
		OverrideEnvVars: []string{"GOMLX_CUDA_LIB_DIR"},
		LinkerEnvVars:   []string{"LD_LIBRARY_PATH"},
		RootEnvVars:     []string{"CUDA_PATH", "CUDA_HOME", "CUDA_ROOT", "CONDA_PREFIX", "VIRTUAL_ENV"},
		RootSubdirs: []string{
			"lib64",
			"lib",
			filepath.Join("targets", targetArch, "lib"),
			filepath.Join("lib", "python*", "site-packages", "nvidia", "cublas", "lib"),
		},
		StandardDirs: []string{
			"/usr/local/cuda/lib64",
			"/usr/local/cuda/lib",
			filepath.Join("/usr/local/cuda/targets", targetArch, "lib"),
			"/usr/local/cuda-*/lib64",
			filepath.Join("/usr/local/cuda-*/targets", targetArch, "lib"),
			"/usr/lib/x86_64-linux-gnu",
			"/usr/lib/aarch64-linux-gnu",
			"/usr/lib64",
			"/usr/lib",
		},
		Hint: "Install the NVIDIA CUDA Toolkit or cuBLASLt runtime library.",
	}
}

// LoadLt lazily opens libcublasLt and binds required cuBLASLt symbols.
func LoadLt() (*LtAPI, error) {
	ltLoadOnce.Do(func() {
		ltLoadedAPI, ltLoadErr = loadLtInternal()
	})
	return ltLoadedAPI, ltLoadErr
}

func loadLtInternal() (*LtAPI, error) {
	lib, err := dynlib.OpenWithSearch(cublasLtSearchConfig())
	if err != nil {
		return nil, errors.Wrapf(ErrUnavailable, "%v", err)
	}
	api := &LtAPI{lib: lib}
	required := []struct {
		fnPtr any
		name  string
	}{
		{&api.ltCreate, "cublasLtCreate"},
		{&api.ltDestroy, "cublasLtDestroy"},
		{&api.ltMatmulDescCreate, "cublasLtMatmulDescCreate"},
		{&api.ltMatmulDescDestroy, "cublasLtMatmulDescDestroy"},
		{&api.ltMatmulDescSetAttr, "cublasLtMatmulDescSetAttribute"},
		{&api.ltMatrixLayoutCreate, "cublasLtMatrixLayoutCreate"},
		{&api.ltMatrixLayoutDestroy, "cublasLtMatrixLayoutDestroy"},
		{&api.ltMatmulPrefCreate, "cublasLtMatmulPreferenceCreate"},
		{&api.ltMatmulPrefDestroy, "cublasLtMatmulPreferenceDestroy"},
		{&api.ltMatmulPrefSetAttr, "cublasLtMatmulPreferenceSetAttribute"},
		{&api.ltGetHeuristic, "cublasLtMatmulAlgoGetHeuristic"},
		{&api.ltMatmul, "cublasLtMatmul"},
	}
	for _, sym := range required {
		if _, err := lib.RegisterFuncFallback(sym.fnPtr, sym.name); err != nil {
			_ = lib.Close()
			return nil, errors.Wrapf(err, "binding cuBLASLt symbol %s", sym.name)
		}
	}
	return api, nil
}

func ltStatusErr(op string, st Status) error {
	if st == StatusSuccess {
		return nil
	}
	return errors.WithStack(&Error{Op: op, Status: st})
}

func (a *LtAPI) Create() (LtHandle, error) {
	var h LtHandle
	if st := a.ltCreate(&h); st != StatusSuccess {
		return 0, ltStatusErr("cublasLtCreate", st)
	}
	return h, nil
}

func (a *LtAPI) Destroy(h LtHandle) error {
	if h == 0 {
		return nil
	}
	return ltStatusErr("cublasLtDestroy", a.ltDestroy(h))
}

// LtPlanKey uniquely identifies a cached cuBLASLt matmul plan (excluding runtime pointers).
type LtPlanKey struct {
	M, N, K     int32 // column-major dims: D[M, N] = op(A)[M, K] * op(B)[K, N]
	TransA      Operation
	TransB      Operation
	AType       DataType
	BType       DataType
	DType       DataType
	BiasType    DataType
	ComputeType ComputeType
	Epilogue    LtEpilogue
}

// LtPlan holds pre-created cuBLASLt descriptors and heuristic algorithm for a fixed GEMM shape/epilogue.
// Not safe for concurrent mutation of its bias pointer; callers synchronize per-handle.
type LtPlan struct {
	Desc          LtMatmulDesc
	ADesc         LtMatrixLayout
	BDesc         LtMatrixLayout
	DDesc         LtMatrixLayout
	Algo          LtMatmulAlgo
	WorkspaceSize uintptr
	HasBias       bool
}

// CreatePlan builds descriptors and queries cuBLASLt's heuristic for key within maxWorkspaceBytes.
// Returns (nil, nil) if cuBLASLt reports no supported algorithm for this configuration.
func (a *LtAPI) CreatePlan(h LtHandle, key LtPlanKey, maxWorkspaceBytes uintptr) (*LtPlan, error) {
	var desc LtMatmulDesc
	scaleType := DataR32F
	if key.DType == DataR64F {
		scaleType = DataR64F
	}
	if st := a.ltMatmulDescCreate(&desc, key.ComputeType, scaleType); st != StatusSuccess {
		return nil, ltStatusErr("cublasLtMatmulDescCreate", st)
	}
	destroyDesc := true
	defer func() {
		if destroyDesc {
			_ = a.ltMatmulDescDestroy(desc)
		}
	}()

	transA := int32(key.TransA)
	transB := int32(key.TransB)
	if st := a.ltMatmulDescSetAttr(desc, ltMatmulDescTransA, unsafe.Pointer(&transA), 4); st != StatusSuccess {
		return nil, ltStatusErr("cublasLtMatmulDescSetAttribute(TRANSA)", st)
	}
	if st := a.ltMatmulDescSetAttr(desc, ltMatmulDescTransB, unsafe.Pointer(&transB), 4); st != StatusSuccess {
		return nil, ltStatusErr("cublasLtMatmulDescSetAttribute(TRANSB)", st)
	}
	ep := uint32(key.Epilogue)
	if st := a.ltMatmulDescSetAttr(desc, ltMatmulDescEpilogue, unsafe.Pointer(&ep), 4); st != StatusSuccess {
		return nil, ltStatusErr("cublasLtMatmulDescSetAttribute(EPILOGUE)", st)
	}
	hasBias := (key.Epilogue & LtEpilogueBias) != 0
	if hasBias {
		// Provide a 16-byte-aligned placeholder pointer for heuristic alignment checks;
		// the actual device pointer is set before each cublasLtMatmul call.
		dummyPtr := driver.DevicePtr(0x100)
		if st := a.ltMatmulDescSetAttr(desc, ltMatmulDescBiasPointer, unsafe.Pointer(&dummyPtr), 8); st != StatusSuccess {
			return nil, ltStatusErr("cublasLtMatmulDescSetAttribute(BIAS_POINTER)", st)
		}
		biasDT := int32(key.BiasType)
		if st := a.ltMatmulDescSetAttr(desc, ltMatmulDescBiasDataType, unsafe.Pointer(&biasDT), 4); st != StatusSuccess {
			return nil, ltStatusErr("cublasLtMatmulDescSetAttribute(BIAS_DATA_TYPE)", st)
		}
	}

	// Column-major matrix dimensions (before transpose):
	aRows, aCols := uint64(key.M), uint64(key.K)
	if key.TransA == OpT {
		aRows, aCols = uint64(key.K), uint64(key.M)
	}
	bRows, bCols := uint64(key.K), uint64(key.N)
	if key.TransB == OpT {
		bRows, bCols = uint64(key.N), uint64(key.K)
	}

	var aDesc, bDesc, dDesc LtMatrixLayout
	if st := a.ltMatrixLayoutCreate(&aDesc, key.AType, aRows, aCols, int64(aRows)); st != StatusSuccess {
		return nil, ltStatusErr("cublasLtMatrixLayoutCreate(A)", st)
	}
	destroyA := true
	defer func() {
		if destroyA {
			_ = a.ltMatrixLayoutDestroy(aDesc)
		}
	}()
	if st := a.ltMatrixLayoutCreate(&bDesc, key.BType, bRows, bCols, int64(bRows)); st != StatusSuccess {
		return nil, ltStatusErr("cublasLtMatrixLayoutCreate(B)", st)
	}
	destroyB := true
	defer func() {
		if destroyB {
			_ = a.ltMatrixLayoutDestroy(bDesc)
		}
	}()
	if st := a.ltMatrixLayoutCreate(&dDesc, key.DType, uint64(key.M), uint64(key.N), int64(key.M)); st != StatusSuccess {
		return nil, ltStatusErr("cublasLtMatrixLayoutCreate(D)", st)
	}
	destroyD := true
	defer func() {
		if destroyD {
			_ = a.ltMatrixLayoutDestroy(dDesc)
		}
	}()

	var pref LtMatmulPreference
	if st := a.ltMatmulPrefCreate(&pref); st != StatusSuccess {
		return nil, ltStatusErr("cublasLtMatmulPreferenceCreate", st)
	}
	defer func() { _ = a.ltMatmulPrefDestroy(pref) }()
	maxWS := uint64(maxWorkspaceBytes)
	if st := a.ltMatmulPrefSetAttr(pref, ltMatmulPrefMaxWorkspaceBytes, unsafe.Pointer(&maxWS), 8); st != StatusSuccess {
		return nil, ltStatusErr("cublasLtMatmulPreferenceSetAttribute(MAX_WORKSPACE)", st)
	}

	var heur LtMatmulHeuristicResult
	var retCount int32
	st := a.ltGetHeuristic(h, desc, aDesc, bDesc, dDesc, dDesc, pref, 1, &heur, &retCount)
	if st != StatusSuccess || retCount == 0 || heur.State != StatusSuccess {
		return nil, nil // unsupported configuration; caller falls back to cublasGemmEx + epilogue kernel
	}

	destroyDesc, destroyA, destroyB, destroyD = false, false, false, false
	return &LtPlan{
		Desc:          desc,
		ADesc:         aDesc,
		BDesc:         bDesc,
		DDesc:         dDesc,
		Algo:          heur.Algo,
		WorkspaceSize: heur.WorkspaceSize,
		HasBias:       hasBias,
	}, nil
}

// DestroyPlan releases cuBLASLt descriptors held by plan.
func (a *LtAPI) DestroyPlan(p *LtPlan) {
	if p == nil {
		return
	}
	if p.Desc != 0 {
		_ = a.ltMatmulDescDestroy(p.Desc)
	}
	if p.ADesc != 0 {
		_ = a.ltMatrixLayoutDestroy(p.ADesc)
	}
	if p.BDesc != 0 {
		_ = a.ltMatrixLayoutDestroy(p.BDesc)
	}
	if p.DDesc != 0 {
		_ = a.ltMatrixLayoutDestroy(p.DDesc)
	}
}

// ExecutePlan runs D = epilogue(alpha * op(A) * op(B) + beta * C + bias) using a cached LtPlan.
// When C is 0 (typically when beta == 0), D is passed as C.
func (a *LtAPI) ExecutePlan(
	h LtHandle,
	p *LtPlan,
	alpha, beta unsafe.Pointer,
	A, B, C, D, bias driver.DevicePtr,
	workspace driver.DevicePtr,
	workspaceBytes uintptr,
	stream driver.Stream,
) error {
	if p.HasBias {
		if st := a.ltMatmulDescSetAttr(p.Desc, ltMatmulDescBiasPointer, unsafe.Pointer(&bias), 8); st != StatusSuccess {
			return ltStatusErr("cublasLtMatmulDescSetAttribute(BIAS_POINTER)", st)
		}
	}
	if C == 0 {
		C = D
	}
	st := a.ltMatmul(
		h, p.Desc,
		alpha,
		A, p.ADesc,
		B, p.BDesc,
		beta,
		C, p.DDesc,
		D, p.DDesc,
		&p.Algo,
		workspace, workspaceBytes,
		stream,
	)
	return ltStatusErr("cublasLtMatmul", st)
}
