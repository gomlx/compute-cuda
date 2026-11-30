// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !race

package pool

type raceMutex struct {
	_ [8]byte
}

func (m *raceMutex) lock()   {}
func (m *raceMutex) unlock() {}
