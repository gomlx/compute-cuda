# Licensing & Attribution Plan — GoMLX Pure-Go CUDA Backend

## 1. Project License Choice

* **Project License:** **Apache License 2.0** (matching GoMLX).
* **Compatibility Summary:**
  * **`llama.cpp` (`ggml-cuda`) — MIT License:** Fully compatible with Apache 2.0. You may incorporate, modify, and redistribute derived code under Apache 2.0, provided you retain the original MIT copyright and permission notices for the derived portions.
  * **HuggingFace `candle` (`candle-kernels`) — Dual MIT OR Apache 2.0:** Fully compatible. Elect to use it under **Apache 2.0** to keep patent-grant terms uniform across the repository (or MIT if you prefer; both are valid).
  * **Nested Third-Party Kernels (e.g., FlashAttention, CUTLASS) — BSD-3-Clause:** Some specialized kernels inside `ggml-cuda` carry BSD-3-Clause headers. BSD-3-Clause is fully compatible with Apache 2.0, provided the original copyright notice and BSD-3 disclaimer are preserved.

> **Disclaimer:** This document is a practical engineering checklist for open-source compliance, not formal legal advice.

---

## 2. Repository Structure for Clean Provenance

Isolate derived kernel code into clearly named subdirectories so humans and automated license scanners (GitHub, `go-licenses`, etc.) can trace provenance unambiguously:

```text
.
├── LICENSE                    # Standard Apache 2.0 license for this repository
├── THIRD_PARTY_NOTICES.md     # Consolidated attributions and full upstream license texts
├── README.md                  # Includes an "Acknowledgments" section
└── kernels/
    ├── candle/
    │   ├── LICENSE            # Upstream candle LICENSE (Apache-2.0 / MIT)
    │   └── *.cu
    └── ggml/
        ├── LICENSE            # Upstream llama.cpp LICENSE (MIT)
        └── *.cu / *.cuh
```

---

## 3. Required Per-File Headers

Whenever a file is copied, adapted, or ported (`.cu`, `.cuh`, or `.go` translations of CUDA logic), place a header at the top of the file that:
1. Preserves the upstream copyright and license (MIT / BSD-3 requirement).
2. Explicitly states that the file was modified for GoMLX (Apache 2.0 Section 4b requirement).

### Template for `ggml-cuda`-derived files
```c
// Derived from llama.cpp (ggml-cuda), Copyright (c) 2023-2026 The ggml authors (MIT License).
// Modified by The GoMLX Authors (2026) for the GoMLX CUDA backend (Apache-2.0).
// See LICENSE and THIRD_PARTY_NOTICES.md for full license terms.
```

### Template for `candle-kernels`-derived files
```c
// Derived from HuggingFace Candle (candle-kernels), Copyright (c) 2023 HuggingFace (Apache-2.0 / MIT).
// Used under the Apache-2.0 license and modified by The GoMLX Authors (2026) for the GoMLX CUDA backend.
// See LICENSE and THIRD_PARTY_NOTICES.md for full license terms.
```

### Template for files with nested BSD-3-Clause code (e.g., FlashAttention / CUTLASS)
```c
// Derived from llama.cpp (ggml-cuda) [MIT] and <Upstream Project>, Copyright (c) <Year> <Author> [BSD-3-Clause].
// Modified by The GoMLX Authors (2026) for the GoMLX CUDA backend (Apache-2.0).
// See LICENSE and THIRD_PARTY_NOTICES.md for full license terms.
```

---

## 4. `THIRD_PARTY_NOTICES.md` Template

Create `THIRD_PARTY_NOTICES.md` at the repository root and keep it updated as new kernels are imported:

```markdown
# Third-Party Notices

This project is licensed under the Apache License 2.0 (see `LICENSE`) and
incorporates code derived from the following open-source projects:

## llama.cpp (ggml-cuda)
- **Source:** https://github.com/ggml-org/llama.cpp
- **Derived files:** `kernels/ggml/`
- **License:** MIT

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## HuggingFace Candle (candle-kernels)
- **Source:** https://github.com/huggingface/candle
- **Derived files:** `kernels/candle/`
- **License:** Dual-licensed under Apache-2.0 or MIT (used under Apache-2.0)

Copyright (c) 2023 HuggingFace

Licensed under the Apache License, Version 2.0 (see root `LICENSE`).
```

*(If any BSD-3-Clause kernels such as FlashAttention or CUTLASS are imported, append a dedicated section with their original copyright line and full BSD-3-Clause text.)*

---

## 5. `README.md` Acknowledgments Snippet

Add a short acknowledgments section to `README.md`:

```markdown
## Acknowledgments

This backend builds upon CUDA kernels adapted from:
- [llama.cpp (`ggml-cuda`)](https://github.com/ggml-org/llama.cpp) (MIT License)
- [HuggingFace Candle (`candle-kernels`)](https://github.com/huggingface/candle) (Apache-2.0 / MIT License)

See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for full copyright and license details.
```

---

## 6. Operational Rules for Antigravity CLI (`agy`)

When importing, copying, or porting code from upstream repositories:

1. **Inspect upstream headers first:** Before copying any `.cu` or `.cuh` file, read its top-of-file license/copyright header to check for nested third-party attributions (e.g., BSD-3-Clause, NVIDIA/CUTLASS, FlashAttention).
2. **Never strip upstream notices:** Preserve all original copyright lines and license identifiers.
3. **Place files in the right provenance folder:** Put `candle-kernels` adaptations under `kernels/candle/` and `ggml-cuda` adaptations under `kernels/ggml/`.
4. **Add the derivative header:** Prepend the matching Section 3 header to every copied or ported file, noting the upstream source commit/path if helpful.
5. **Update `THIRD_PARTY_NOTICES.md`:** Whenever a new upstream source or nested license (like BSD-3-Clause) is introduced, add its full license text and file paths to `THIRD_PARTY_NOTICES.md`.
6. **Avoid GPL / AGPL / proprietary code:** Do not copy kernels from GPL-licensed projects or NVIDIA proprietary (non-open-source) sources.