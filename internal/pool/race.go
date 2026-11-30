// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build race

package pool

import "sync"

type raceMutex struct {
	sync.Mutex
}

func (m *raceMutex) lock()   { m.Lock() }
func (m *raceMutex) unlock() { m.Unlock() }
