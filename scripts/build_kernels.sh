#!/usr/bin/env bash
# Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
#
# Compiles .cu CUDA kernel sources into embedded PTX artifacts under internal/ptx/.
# Prefers CUDA 12.x nvcc when available so emitted PTX ISA is backward-compatible with
# CUDA 12.x drivers (e.g., Turing RTX 2080 Ti) while forward-JITing onto CUDA 13.x / Blackwell.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/internal/ptx"

if [[ -n "${NVCC:-}" ]]; then
    NVCC_BIN="${NVCC}"
elif [[ -x "/usr/bin/nvcc" ]]; then
    NVCC_BIN="/usr/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
else
    echo "error: nvcc not found (set NVCC=/path/to/nvcc)" >&2
    exit 1
fi

ARCH="${CUDA_PTX_ARCH:-compute_75}"
echo "Building PTX with ${NVCC_BIN} (-arch=${ARCH})..."
"${NVCC_BIN}" --version | tail -n 2

mkdir -p "${OUT_DIR}"

MODULES=(bootstrap unary binary convert shape reduce dot conv_pool_bn fused linear_attn quant elem_vm elem_vm_reduce)
# Ampere+ (sm_80) modules lazy-loaded only when DeviceInfo.SupportsInt8TensorCore() is true.
MODULES_SM80=(quant_mmq quant_repack quant_fp4_tc conv1d_tc sdpa_fa2 linear_attn_tc)

for mod in "${MODULES[@]}"; do
    src="${ROOT_DIR}/kernels/gomlx/${mod}.cu"
    dst="${OUT_DIR}/gen_${mod}.ptx"
    "${NVCC_BIN}" --ptx -arch="${ARCH}" -O3 \
        -I"${ROOT_DIR}/kernels/gomlx" \
        "${src}" -o "${dst}"
    echo "Generated ${dst} ($(wc -c < "${dst}") bytes)"
done

ARCH_SM80="${CUDA_PTX_ARCH_SM80:-compute_80}"
for mod in "${MODULES_SM80[@]}"; do
    src="${ROOT_DIR}/kernels/gomlx/${mod}.cu"
    dst="${OUT_DIR}/gen_${mod}.ptx"
    "${NVCC_BIN}" --ptx -arch="${ARCH_SM80}" -O3 \
        -I"${ROOT_DIR}/kernels/gomlx" \
        "${src}" -o "${dst}"
    echo "Generated ${dst} (${ARCH_SM80}, $(wc -c < "${dst}") bytes)"
done

# Ada/Hopper/Blackwell (sm_89+) modules lazy-loaded only when DeviceInfo.SupportsFP8TensorCore() is true.
MODULES_SM89=(quant_fp4_fp8)
ARCH_SM89="${CUDA_PTX_ARCH_SM89:-compute_89}"
for mod in "${MODULES_SM89[@]}"; do
    src="${ROOT_DIR}/kernels/gomlx/${mod}.cu"
    dst="${OUT_DIR}/gen_${mod}.ptx"
    "${NVCC_BIN}" --ptx -arch="${ARCH_SM89}" -O3 \
        -I"${ROOT_DIR}/kernels/gomlx" \
        "${src}" -o "${dst}"
    echo "Generated ${dst} (${ARCH_SM89}, $(wc -c < "${dst}") bytes)"
done
