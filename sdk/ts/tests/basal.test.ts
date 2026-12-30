import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { BasalWasmEngine } from "../src/index.ts";

function loadWasmBytes(): Uint8Array {
  const candidates = [
    resolve(import.meta.dir, "../../../target/wasm32-unknown-unknown/wasm/basal_wasm.wasm"),
    resolve(import.meta.dir, "../../../target/wasm32-unknown-unknown/release/basal_wasm.wasm"),
    resolve(import.meta.dir, "../../../demo/basal_wasm.wasm"),
  ];
  for (const p of candidates) {
    try {
      return new Uint8Array(readFileSync(p));
    } catch {
      // try next
    }
  }
  throw new Error(
    "basal_wasm.wasm not found. Build with `cargo build -p basal-wasm --target wasm32-unknown-unknown --profile wasm`.",
  );
}

describe("BasalWasmEngine live smoke and math invariants", () => {
  test("XOR context reversal works in WebAssembly", async () => {
    const engine = await BasalWasmEngine.fromBytes(loadWasmBytes(), {
      epsilon_explore: 0.0,
    });
    try {
      for (let i = 0; i < 40; i++) {
        const fresh = i % 2 === 0;
        const proposed = Math.floor(i / 2) % 2;
        const dec = engine.decide({
          entity_id: "wasm_athlete",
          context: { state_vec: [fresh ? -1.0 : 1.0] },
          candidates: ["push_hard", "deload_soft"],
          proposed_idx: proposed,
        });
        let reward = -0.3;
        if (fresh && dec.executed_action_id === "push_hard") reward = 1.0;
        else if (!fresh && dec.executed_action_id === "deload_soft") reward = 1.0;
        else if (!fresh && dec.executed_action_id === "push_hard") reward = -0.7;

        expect(engine.outcome({ trace_id: dec.trace_id, reward })).toBe(true);
      }

      const dFresh = engine.decide({
        entity_id: "wasm_athlete",
        context: { state_vec: [-1.0] },
        candidates: ["push_hard", "deload_soft"],
        proposed_idx: 1,
      });
      const dFatigued = engine.decide({
        entity_id: "wasm_athlete",
        context: { state_vec: [1.0] },
        candidates: ["push_hard", "deload_soft"],
        proposed_idx: 0,
      });

      expect(dFresh.mode).toBe("steer");
      expect(dFresh.recommended_action_id).toBe("push_hard");
      expect(dFatigued.mode).toBe("steer");
      expect(dFatigued.recommended_action_id).toBe("deload_soft");
    } finally {
      engine.close();
    }
  });

  test("1-shot veto blocks offending action and rehabilitates on bumpVersion + Cyrillic text", async () => {
    const engine = await BasalWasmEngine.fromBytes(loadWasmBytes(), {
      epsilon_explore: 0.0,
    });
    try {
      const ctx = { text: "Ошибка сборки SQLSTATE_23505 без миграции 🚀" };
      const d1 = engine.decide({
        entity_id: "repo_ru",
        context: ctx,
        candidates: ["go_test", "go_generate"],
        proposed_idx: 0,
      });
      expect(d1.mode).toBe("pass");
      engine.outcome({ trace_id: d1.trace_id, reward: -1.0, catastrophic: true });

      const d2 = engine.decide({
        entity_id: "repo_ru",
        context: ctx,
        candidates: ["go_test", "go_generate"],
        proposed_idx: 0,
      });
      expect(d2.mode).toBe("steer");
      expect(d2.reason).toBe("precedent_veto");
      expect(d2.recommended_action_id).toBe("go_generate");

      const ver = engine.bumpVersion("repo_ru");
      expect(ver).toBeGreaterThanOrEqual(2);

      const d3 = engine.decide({
        entity_id: "repo_ru",
        context: ctx,
        candidates: ["go_test"],
        proposed_idx: 0,
      });
      expect(d3.mode).toBe("pass");
    } finally {
      engine.close();
    }
  });

  test("AuditOPE reports insufficient_overlap honestly when epsilon_explore=0", async () => {
    const engine = await BasalWasmEngine.fromBytes(loadWasmBytes(), {
      epsilon_explore: 0.0,
    });
    try {
      for (let i = 0; i < 40; i++) {
        const d = engine.decide({
          entity_id: "ope_user",
          context: { state_vec: [1.0] },
          candidates: ["a", "b"],
          proposed_idx: 0,
        });
        engine.outcome({ trace_id: d.trace_id, reward: d.executed_idx === 1 ? 1.0 : -0.5 });
      }
      const rep = engine.auditOpe();
      expect(rep.status).toBe("insufficient_overlap");
      expect(engine.stats().entity_footprint_bytes).toBeLessThanOrEqual(3584);
    } finally {
      engine.close();
    }
  });

  test("v1.1.0 presets, array-of-pairs scalars, and max_pending_traces work in WASM", async () => {
    const engine = await BasalWasmEngine.fromBytes(loadWasmBytes(), {
      preset: "router",
      max_pending_traces: 64,
    });
    try {
      for (let i = 0; i < 90; i++) {
        const d = engine.decide({
          entity_id: "wasm_v110",
          context: {
            text: "client=ios_18.4 tier=pro",
            scalars: [
              ["fatigue", 0.4],
              ["streak", 3.0],
            ],
          },
          candidates: ["a", "b"],
          proposed_idx: 0,
        });
        expect(d.candidates.length).toBe(2);
      }
      const st = engine.stats();
      expect(st.pending_traces).toBeLessThanOrEqual(64);
      expect(st.evicted_pending_traces).toBeGreaterThanOrEqual(26);
    } finally {
      engine.close();
    }
  });
});
