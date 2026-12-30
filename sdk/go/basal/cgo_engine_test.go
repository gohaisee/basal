//go:build cgo && basal_cgo

package basal_test

import (
	"testing"

	"github.com/gohaisee/basal/sdk/go/basal"
)

func TestEmbeddedCGOEngine(t *testing.T) {
	eng, err := basal.OpenEmbedded("", `{"epsilon_explore":0.0}`)
	if err != nil {
		t.Fatalf("OpenEmbedded: %v", err)
	}
	defer eng.Close()

	dec, err := eng.Decide(basal.DecideRequest{
		EntityID: "cgo_ent",
		Context:  basal.Context{Text: "go test ./...", StateVec: []float32{0.5, -0.5}},
		Candidates: []basal.Candidate{
			{ActionID: "run_tests"},
			{ActionID: "run_codegen"},
		},
	})
	if err != nil {
		t.Fatalf("Decide: %v", err)
	}
	applied, err := eng.Outcome(basal.OutcomeRequest{
		TraceID:      dec.TraceID,
		Reward:       -1.0,
		Catastrophic: true,
		ErrorSig:     4012,
	})
	if err != nil || !applied {
		t.Fatalf("Outcome: applied=%v err=%v", applied, err)
	}
	dec2, err := eng.Decide(basal.DecideRequest{
		EntityID: "cgo_ent",
		Context:  basal.Context{Text: "go test ./...", StateVec: []float32{0.5, -0.5}},
		Candidates: []basal.Candidate{
			{ActionID: "run_tests"},
			{ActionID: "run_codegen"},
		},
	})
	if err != nil {
		t.Fatalf("Decide 2: %v", err)
	}
	if dec2.Mode != basal.ModeSteer || dec2.RecommendedActionID != "run_codegen" {
		t.Fatalf("expected steer to run_codegen after veto, got mode=%s action=%s", dec2.Mode, dec2.RecommendedActionID)
	}
	ver, err := eng.BumpVersion("cgo_ent")
	if err != nil || ver < 2 {
		t.Fatalf("BumpVersion: ver=%d err=%v", ver, err)
	}
	st, err := eng.Stats()
	if err != nil {
		t.Fatalf("Stats: %v", err)
	}
	if st.TotalOutcomes != 1 || st.EntityFootprintBytes > 3584 {
		t.Fatalf("unexpected stats: %+v", st)
	}
	rep, err := eng.AuditOPE()
	if err != nil {
		t.Fatalf("AuditOPE: %v", err)
	}
	if rep.Status == "valid" {
		t.Fatalf("expected non-valid OPE with 1 sample")
	}

	// Verify preset + unknown field rejection via C-ABI.
	routerEng, err := basal.OpenEmbedded("", `{"preset":"router","max_pending_traces":128}`)
	if err != nil {
		t.Fatalf("OpenEmbedded router preset: %v", err)
	}
	routerEng.Close()
	if badEng, err := basal.OpenEmbedded("", `{"unknown_flag":true}`); err == nil {
		badEng.Close()
		t.Fatalf("expected unknown config field to fail")
	}
}
