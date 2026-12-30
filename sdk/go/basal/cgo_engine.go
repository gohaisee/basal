//go:build cgo && basal_cgo

package basal

/*
#cgo CFLAGS: -I${SRCDIR}/../../../crates/basal-capi/include
#cgo LDFLAGS: -L${SRCDIR}/../../../target/release -lbasal_capi
#include <stdlib.h>
#include "basal.h"
*/
import "C"

import (
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

// EmbeddedEngine runs basal in-process via cgo against libbasal_capi.
type EmbeddedEngine struct {
	mu  sync.Mutex
	ptr *C.BasalEngine
}

// OpenEmbedded opens a persistent (or in-memory when stateDir == "") embedded engine via C-ABI.
func OpenEmbedded(stateDir string, configJSON string) (*EmbeddedEngine, error) {
	var cDir *C.char
	if stateDir != "" {
		cDir = C.CString(stateDir)
		defer C.free(unsafe.Pointer(cDir))
	}
	var cCfg *C.char
	if configJSON != "" {
		cCfg = C.CString(configJSON)
		defer C.free(unsafe.Pointer(cCfg))
	}
	var errOut *C.char
	ptr := C.basal_open(cDir, cCfg, &errOut)
	if errOut != nil {
		msg := C.GoString(errOut)
		C.basal_free_str(errOut)
		return nil, fmt.Errorf("basal_open: %s", msg)
	}
	if ptr == nil {
		return nil, errors.New("basal_open returned null handle")
	}
	return &EmbeddedEngine{ptr: ptr}, nil
}

// Close flushes and releases the underlying engine. Safe to call multiple times.
func (e *EmbeddedEngine) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr != nil {
		C.basal_close(e.ptr)
		e.ptr = nil
	}
}

// Decide evaluates candidates in-process.
func (e *EmbeddedEngine) Decide(req DecideRequest) (Decision, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return Decision{}, errors.New("basal engine is closed")
	}
	raw, err := json.Marshal(req)
	if err != nil {
		return Decision{}, err
	}
	cReq := C.CString(string(raw))
	defer C.free(unsafe.Pointer(cReq))

	var errOut *C.char
	cResp := C.basal_decide_json(e.ptr, cReq, &errOut)
	if errOut != nil {
		msg := C.GoString(errOut)
		C.basal_free_str(errOut)
		return Decision{}, fmt.Errorf("basal_decide_json: %s", msg)
	}
	if cResp == nil {
		return Decision{}, errors.New("basal_decide_json returned null")
	}
	defer C.basal_free_str(cResp)
	var dec Decision
	if err := json.Unmarshal([]byte(C.GoString(cResp)), &dec); err != nil {
		return Decision{}, err
	}
	return dec, nil
}

// Outcome records an outcome in-process.
func (e *EmbeddedEngine) Outcome(req OutcomeRequest) (bool, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return false, errors.New("basal engine is closed")
	}
	term := C.int32_t(1)
	if req.Terminal != nil && !*req.Terminal {
		term = 0
	}
	cat := C.int32_t(0)
	if req.Catastrophic {
		cat = 1
	}
	var errOut *C.char
	rc := C.basal_outcome_with_sig(
		e.ptr,
		C.uint64_t(req.TraceID),
		C.float(req.Reward),
		term,
		cat,
		C.uint32_t(req.ErrorSig),
		&errOut,
	)
	if errOut != nil {
		msg := C.GoString(errOut)
		C.basal_free_str(errOut)
		return false, fmt.Errorf("basal_outcome_with_sig: %s", msg)
	}
	if rc < 0 {
		return false, errors.New("basal_outcome_with_sig failed")
	}
	return rc == 1, nil
}

// BumpVersion increments entity context_version and clears stale vetoes.
func (e *EmbeddedEngine) BumpVersion(entityID string) (uint32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return 0, errors.New("basal engine is closed")
	}
	cID := C.CString(entityID)
	defer C.free(unsafe.Pointer(cID))
	var errOut *C.char
	ver := C.basal_bump_version(e.ptr, cID, &errOut)
	if errOut != nil {
		msg := C.GoString(errOut)
		C.basal_free_str(errOut)
		return 0, fmt.Errorf("basal_bump_version: %s", msg)
	}
	if ver < 0 {
		return 0, errors.New("basal_bump_version failed")
	}
	return uint32(ver), nil
}

// AuditOPE computes the honest SN-Switch-DR OPE audit report in-process.
func (e *EmbeddedEngine) AuditOPE() (OpeReport, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return OpeReport{}, errors.New("basal engine is closed")
	}
	var errOut *C.char
	cResp := C.basal_audit_ope_json(e.ptr, &errOut)
	if errOut != nil {
		msg := C.GoString(errOut)
		C.basal_free_str(errOut)
		return OpeReport{}, fmt.Errorf("basal_audit_ope_json: %s", msg)
	}
	if cResp == nil {
		return OpeReport{}, errors.New("basal_audit_ope_json returned null")
	}
	defer C.basal_free_str(cResp)
	var rep OpeReport
	if err := json.Unmarshal([]byte(C.GoString(cResp)), &rep); err != nil {
		return OpeReport{}, err
	}
	return rep, nil
}

// Stats returns runtime diagnostics for the embedded engine.
func (e *EmbeddedEngine) Stats() (Stats, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return Stats{}, errors.New("basal engine is closed")
	}
	var errOut *C.char
	cResp := C.basal_stats_json(e.ptr, &errOut)
	if errOut != nil {
		msg := C.GoString(errOut)
		C.basal_free_str(errOut)
		return Stats{}, fmt.Errorf("basal_stats_json: %s", msg)
	}
	if cResp == nil {
		return Stats{}, errors.New("basal_stats_json returned null")
	}
	defer C.basal_free_str(cResp)
	var st Stats
	if err := json.Unmarshal([]byte(C.GoString(cResp)), &st); err != nil {
		return Stats{}, err
	}
	return st, nil
}
