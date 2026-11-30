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

"${NVCC_BIN}" --ptx -arch="${ARCH}" -O3 \
    "${ROOT_DIR}/kernels/gomlx/bootstrap.cu" \
    -o "${OUT_DIR}/gen_bootstrap.ptx"

echo "Generated ${OUT_DIR}/gen_bootstrap.ptx ($(wc -c < "${OUT_DIR}/gen_bootstrap.ptx") bytes)"
