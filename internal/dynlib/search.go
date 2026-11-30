// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package dynlib

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"github.com/pkg/errors"
)

// SearchConfig configures multi-path shared library discovery and diagnostic error reporting.
type SearchConfig struct {
	// DisplayName is a human-readable name for the library (e.g., "CUDA driver library").
	DisplayName string
	// LibNames are candidate shared library filenames tried in priority order
	// (e.g., ["libcuda.so.1", "libcuda.so"]).
	LibNames []string
	// OverrideEnvVars are environment variables containing explicit directory lists
	// (separated by os.PathListSeparator) searched BEFORE OS dynamic linker defaults.
	OverrideEnvVars []string
	// LinkerEnvVars are standard OS loader environment variables (e.g., "LD_LIBRARY_PATH"
	// on Unix, "PATH" on Windows) reported in diagnostics alongside OS linker defaults.
	LinkerEnvVars []string
	// RootEnvVars are installation-root environment variables (e.g., "CUDA_PATH", "CUDA_HOME",
	// "CUDA_ROOT", "CONDA_PREFIX", "VIRTUAL_ENV") whose platform library subdirectories are searched.
	RootEnvVars []string
	// RootSubdirs are relative subdirectories appended to each non-empty RootEnvVars entry
	// (e.g., ["lib64", "lib", "targets/x86_64-linux/lib"]). Entries may contain filepath.Glob patterns.
	RootSubdirs []string
	// StandardDirs are OS/distribution fallback directories (may contain filepath.Glob patterns
	// such as "/usr/local/cuda-*/lib64", which are expanded newest-first).
	StandardDirs []string
	// Hint is an actionable remediation message appended when no library is found.
	Hint string
}

// LinuxTargetArch returns the NVIDIA CUDA targets subdirectory name for the current GOARCH
// (e.g., "x86_64-linux", "sbsa-linux" / "aarch64-linux").
func LinuxTargetArch() string {
	switch runtime.GOARCH {
	case "arm64":
		return "sbsa-linux"
	default:
		return "x86_64-linux"
	}
}

// OpenWithSearch locates and opens the first matching shared library according to cfg:
//  1. Explicit directories from OverrideEnvVars (e.g., GOMLX_CUDA_LIB_DIR).
//  2. Bare LibNames via the OS dynamic linker (LD_LIBRARY_PATH, /etc/ld.so.cache, system paths / Windows PATH).
//  3. Library subdirectories under RootEnvVars (e.g., CUDA_PATH, CUDA_HOME, CUDA_ROOT, CONDA_PREFIX).
//  4. Standard fallback directories (StandardDirs, including expanded globs newest-first).
//
// If no candidate can be opened, it returns an error wrapping ErrLibraryNotFound that clearly
// lists candidate filenames, checked environment variables (with their current values),
// all searched locations, underlying loader errors, and cfg.Hint.
func OpenWithSearch(cfg SearchConfig) (*Library, error) {
	if len(cfg.LibNames) == 0 {
		return nil, errors.Wrap(ErrLibraryNotFound, "dynlib.OpenWithSearch: no library names provided")
	}

	var loaderErrs []string

	// Helper to collect deduplicated directories.
	seenDirs := make(map[string]bool)
	addDir := func(dst *[]string, raw string) {
		p := strings.TrimSpace(raw)
		if p == "" {
			return
		}
		p = filepath.Clean(p)
		if !seenDirs[p] {
			seenDirs[p] = true
			*dst = append(*dst, p)
		}
	}
	addGlobOrDir := func(dst *[]string, pattern string) {
		if strings.ContainsAny(pattern, "*?[") {
			matches, err := filepath.Glob(pattern)
			if err != nil || len(matches) == 0 {
				return
			}
			// Sort descending so newer versioned directories (e.g. cuda-13.3 before cuda-12.4) win.
			slices.Sort(matches)
			slices.Reverse(matches)
			for _, m := range matches {
				addDir(dst, m)
			}
			return
		}
		addDir(dst, pattern)
	}

	appendLoaderErr := func(path string, err error) {
		msg := err.Error()
		if strings.HasPrefix(msg, path+":") {
			loaderErrs = append(loaderErrs, msg)
		} else {
			loaderErrs = append(loaderErrs, path+": "+msg)
		}
	}

	// 1. Explicit override directories (e.g. GOMLX_CUDA_LIB_DIR).
	var overrideDirs []string
	for _, envVar := range cfg.OverrideEnvVars {
		if val := os.Getenv(envVar); val != "" {
			for _, d := range filepath.SplitList(val) {
				addDir(&overrideDirs, d)
			}
		}
	}
	for _, dir := range overrideDirs {
		for _, name := range cfg.LibNames {
			full := filepath.Join(dir, name)
			handle, err := openLibrary(full)
			if err == nil {
				return &Library{path: full, handle: handle}, nil
			}
			appendLoaderErr(full, err)
		}
	}

	// 2. Bare library names via OS dynamic linker (respects LD_LIBRARY_PATH, /etc/ld.so.cache, PATH, etc.).
	for _, name := range cfg.LibNames {
		handle, err := openLibrary(name)
		if err == nil {
			return &Library{path: name, handle: handle}, nil
		}
		appendLoaderErr(name, err)
	}

	// 3. Installation-root environment variables (CUDA_PATH, CUDA_HOME, CUDA_ROOT, CONDA_PREFIX, ...).
	var envRootDirs []string
	for _, envVar := range cfg.RootEnvVars {
		val := strings.TrimSpace(os.Getenv(envVar))
		if val == "" {
			continue
		}
		for _, sub := range cfg.RootSubdirs {
			if sub == "" {
				addDir(&envRootDirs, val)
			} else {
				addGlobOrDir(&envRootDirs, filepath.Join(val, sub))
			}
		}
		addDir(&envRootDirs, val)
	}

	// 4. Standard OS / CUDA Toolkit directories.
	var standardDirs []string
	for _, entry := range cfg.StandardDirs {
		addGlobOrDir(&standardDirs, entry)
	}

	fallbackDirs := make([]string, 0, len(envRootDirs)+len(standardDirs))
	fallbackDirs = append(fallbackDirs, envRootDirs...)
	fallbackDirs = append(fallbackDirs, standardDirs...)

	for _, dir := range fallbackDirs {
		for _, name := range cfg.LibNames {
			full := filepath.Join(dir, name)
			if _, statErr := os.Stat(full); statErr != nil {
				continue
			}
			handle, err := openLibrary(full)
			if err == nil {
				return &Library{path: full, handle: handle}, nil
			}
			appendLoaderErr(full, err)
		}
	}

	return nil, formatNotFoundError(cfg, overrideDirs, envRootDirs, standardDirs, loaderErrs)
}

func formatNotFoundError(
	cfg SearchConfig,
	overrideDirs, envRootDirs, standardDirs, loaderErrs []string,
) error {
	display := cfg.DisplayName
	if display == "" {
		display = "shared library"
	}

	var b strings.Builder
	fmt.Fprintf(&b, "could not find %s (tried: %s)", display, strings.Join(cfg.LibNames, ", "))

	// Environment variables inspected.
	allEnvVars := make([]string, 0, len(cfg.OverrideEnvVars)+len(cfg.LinkerEnvVars)+len(cfg.RootEnvVars))
	allEnvVars = append(allEnvVars, cfg.OverrideEnvVars...)
	allEnvVars = append(allEnvVars, cfg.LinkerEnvVars...)
	allEnvVars = append(allEnvVars, cfg.RootEnvVars...)
	if len(allEnvVars) > 0 {
		b.WriteString("\n  Environment variables checked:")
		seenEnv := make(map[string]bool, len(allEnvVars))
		for _, envVar := range allEnvVars {
			if seenEnv[envVar] {
				continue
			}
			seenEnv[envVar] = true
			if val, ok := os.LookupEnv(envVar); ok && val != "" {
				fmt.Fprintf(&b, "\n    - %s=%q", envVar, val)
			} else {
				fmt.Fprintf(&b, "\n    - %s: (not set)", envVar)
			}
		}
	}

	// Search locations checked.
	b.WriteString("\n  Search locations:")
	if len(overrideDirs) > 0 {
		fmt.Fprintf(&b, "\n    - Explicit override dirs: %s", strings.Join(overrideDirs, ", "))
	}
	if runtime.GOOS == "windows" {
		b.WriteString("\n    - Windows DLL search paths (application dir, System32, PATH)")
	} else {
		b.WriteString("\n    - OS dynamic linker search paths (LD_LIBRARY_PATH, /etc/ld.so.cache, system library dirs)")
	}
	if len(envRootDirs) > 0 {
		fmt.Fprintf(&b, "\n    - Env-derived dirs: %s", strings.Join(envRootDirs, ", "))
	}
	if len(standardDirs) > 0 {
		fmt.Fprintf(&b, "\n    - Standard dirs: %s", strings.Join(standardDirs, ", "))
	}

	if cfg.Hint != "" {
		fmt.Fprintf(&b, "\n  Hint: %s", cfg.Hint)
	}
	if len(loaderErrs) > 0 {
		fmt.Fprintf(&b, "\n  Loader errors: %s", strings.Join(loaderErrs, "; "))
	}

	return errors.Wrap(ErrLibraryNotFound, b.String())
}
