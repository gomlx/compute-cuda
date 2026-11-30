// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package pool

import _ "unsafe"

//go:linkname runtime_procPin runtime.procPin
func runtime_procPin() int

//go:linkname runtime_procUnpin runtime.procUnpin
func runtime_procUnpin()
