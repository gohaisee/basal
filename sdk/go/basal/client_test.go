package basal_test

import (
	"context"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/gohaisee/basal/sdk/go/basal"
)

func startBasalServer(t *testing.T, epsilon string) (*basal.Client, func()) {
	t.Helper()

	binPath := filepath.Join("..", "..", "..", "target", "release", "basal")
	if _, err := os.Stat(binPath); err != nil {
		t.Fatalf("basal binary not found at %s (build with `cargo build --release -p basal-cli`): %v", binPath, err)
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen free port: %v", err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()

	stateDir := t.TempDir()
	cmd := exec.Command(binPath, "serve", "--state-dir", stateDir, "--http", addr, "--epsilon", epsilon)
	if err := cmd.Start(); err != nil {
		t.Fatalf("start basal serve: %v", err)
	}

	client := basal.NewClient("http://" + addr)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	ready := false
	for i := 0; i < 50; i++ {
		if err := client.Healthz(ctx); err == nil {
			ready = true
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if !ready {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("basal serve did not become healthy on %s", addr)
	}

	cleanup := func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}
	return client, cleanup
}

func TestHTTPClientXORAndVetoRehabilitation(t *testing.T) {
	client, cleanup := startBasalServer(t, "0.0")
	defer cleanup()

	ctx := context.Background()
	cands := []basal.Candidate{
		{ActionID: "push_hard"},
		{ActionID: "deload_soft"},
	}

	// Train XOR context reversal via HTTP.
	for step := 0; step < 36; step++ {
		isFresh := step%2 == 0
		vec := []float32{1.0}
		if isFresh {
			vec = []float32{-1.0}
		}
		prop := (step / 2) % 2
		dec, err := client.Decide(ctx, basal.DecideRequest{
			EntityID:    "go_user_1",
			Context:     basal.Context{StateVec: vec},
			Candidates:  cands,
			ProposedIdx: basal.IntPtr(prop),
		})
		if err != nil {
			t.Fatalf("decide step %d: %v", step, err)
		}
		reward := float32(-0.3)
		if isFresh && dec.ExecutedActionID == "push_hard" {
			reward = 1.0
		} else if !isFresh && dec.ExecutedActionID == "deload_soft" {
			reward = 1.0
		} else if !isFresh && dec.ExecutedActionID == "push_hard" {
			reward = -0.7
		}
		applied, err := client.Outcome(ctx, basal.OutcomeRequest{
			TraceID: dec.TraceID,
			Reward:  reward,
		})
		if err != nil || !applied {
			t.Fatalf("outcome step %d: applied=%v err=%v", step, applied, err)
		}
	}

	decFresh, err := client.Decide(ctx, basal.DecideRequest{
		EntityID:    "go_user_1",
		Context:     basal.Context{StateVec: []float32{-1.0}},
		Candidates:  cands,
		ProposedIdx: basal.IntPtr(1),
	})
	if err != nil {
		t.Fatalf("decide fresh: %v", err)
	}
	if decFresh.RecommendedActionID != "push_hard" || decFresh.Mode != basal.ModeSteer {
		t.Fatalf("expected steer to push_hard, got mode=%s action=%s", decFresh.Mode, decFresh.RecommendedActionID)
	}

	// Test 1-shot veto and BumpVersion rehabilitation.
	vetoCands := []basal.Candidate{{ActionID: "run_migrations"}}
	d1, err := client.Decide(ctx, basal.DecideRequest{
		EntityID:   "repo_go_service",
		Context:    basal.Context{Text: "schema edited without codegen"},
		Candidates: vetoCands,
	})
	if err != nil {
		t.Fatalf("decide veto seed: %v", err)
	}
	if _, err := client.Outcome(ctx, basal.OutcomeRequest{
		TraceID:      d1.TraceID,
		Reward:       -1.0,
		Catastrophic: true,
	}); err != nil {
		t.Fatalf("catastrophic outcome: %v", err)
	}

	d2, err := client.Decide(ctx, basal.DecideRequest{
		EntityID:   "repo_go_service",
		Context:    basal.Context{Text: "schema edited without codegen"},
		Candidates: vetoCands,
	})
	if err != nil {
		t.Fatalf("decide veto check: %v", err)
	}
	if d2.Mode != basal.ModeVeto {
		t.Fatalf("expected veto, got %s", d2.Mode)
	}

	ver, err := client.BumpVersion(ctx, "repo_go_service")
	if err != nil || ver < 2 {
		t.Fatalf("bump version: ver=%d err=%v", ver, err)
	}
	d3, err := client.Decide(ctx, basal.DecideRequest{
		EntityID:   "repo_go_service",
		Context:    basal.Context{Text: "schema edited without codegen"},
		Candidates: vetoCands,
	})
	if err != nil {
		t.Fatalf("decide post-bump: %v", err)
	}
	if d3.Mode != basal.ModePass {
		t.Fatalf("expected rehabilitated pass after BumpVersion, got %s", d3.Mode)
	}

	// Stats & OPE check (with epsilon=0.0, OPE must be honest: insufficient_overlap or insufficient_samples).
	stats, err := client.Stats(ctx)
	if err != nil {
		t.Fatalf("stats: %v", err)
	}
	if stats.EntityFootprintBytes > 3584 {
		t.Fatalf("entity footprint %d > 3584", stats.EntityFootprintBytes)
	}
	ope, err := client.AuditOPE(ctx)
	if err != nil {
		t.Fatalf("audit ope: %v", err)
	}
	if ope.Status == "valid" {
		t.Fatalf("expected non-valid OPE with epsilon=0.0, got valid")
	}
}

func TestHTTPClientConcurrentRaceSafety(t *testing.T) {
	client, cleanup := startBasalServer(t, "0.05")
	defer cleanup()

	ctx := context.Background()
	var wg sync.WaitGroup
	errCh := make(chan error, 8)

	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < 15; i++ {
				dec, err := client.Decide(ctx, basal.DecideRequest{
					EntityID: fmt.Sprintf("worker_%d", worker),
					Context:  basal.Context{Text: "concurrent load check"},
					Candidates: []basal.Candidate{
						{ActionID: "fast_path"},
						{ActionID: "safe_path"},
					},
				})
				if err != nil {
					errCh <- err
					return
				}
				if _, err := client.Outcome(ctx, basal.OutcomeRequest{
					TraceID: dec.TraceID,
					Reward:  0.8,
				}); err != nil {
					errCh <- err
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent worker error: %v", err)
	}
}
