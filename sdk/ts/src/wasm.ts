import type {
  DecideRequest,
  Decision,
  EngineConfigOverrides,
  EngineStats,
  OpeReport,
  OutcomeRequest,
} from "./types.ts";

interface BasalWasmExports {
  memory: WebAssembly.Memory;
  wasm_alloc(len: number): number;
  wasm_free(ptr: number, len: number): void;
  wasm_engine_new(cfgPtr: number, cfgLen: number): number;
  wasm_engine_free(handle: number): void;
  wasm_set_clock(handle: number, lo: number, hi: number): number;
  wasm_decide_json(handle: number, reqPtr: number, reqLen: number): bigint;
  wasm_outcome(
    handle: number,
    traceLo: number,
    traceHi: number,
    reward: number,
    terminal: number,
    catastrophic: number,
  ): number;
  wasm_bump_version(handle: number, entityPtr: number, entityLen: number): number;
  wasm_audit_ope_json(handle: number): bigint;
  wasm_stats_json(handle: number): bigint;
}

const encoder = new TextEncoder();
const decoder = new TextDecoder();

/**
 * Zero-import WebAssembly wrapper for `basal_wasm.wasm` (runs in Bun, Node, and browsers).
 */
export class BasalWasmEngine {
  private readonly exports: BasalWasmExports;
  private handle: number;

  private constructor(exports: BasalWasmExports, handle: number) {
    this.exports = exports;
    this.handle = handle;
  }

  static async fromBytes(
    wasmBytes: BufferSource,
    config: EngineConfigOverrides = {},
  ): Promise<BasalWasmEngine> {
    const instantiated = await WebAssembly.instantiate(wasmBytes, {});
    const instance =
      instantiated instanceof WebAssembly.Instance ? instantiated : instantiated.instance;
    const exports = instance.exports as unknown as BasalWasmExports;

    const cfgJson = JSON.stringify(config);
    const { ptr, len } = writeUtf8(exports, cfgJson);
    const handle = exports.wasm_engine_new(ptr, len);
    exports.wasm_free(ptr, len);
    if (handle === 0) {
      throw new Error("basal_wasm: failed to initialize engine with provided config");
    }
    return new BasalWasmEngine(exports, handle);
  }

  setClockUnixSeconds(unixSeconds: number): void {
    this.ensureOpen();
    const big = BigInt(Math.floor(unixSeconds));
    const lo = Number(big & 0xffff_ffffn);
    const hi = Number((big >> 32n) & 0xffff_ffffn);
    this.exports.wasm_set_clock(this.handle, lo, hi);
  }

  decide(req: DecideRequest): Decision {
    this.ensureOpen();
    const { ptr, len } = writeUtf8(this.exports, JSON.stringify(req));
    const packed = this.exports.wasm_decide_json(this.handle, ptr, len);
    this.exports.wasm_free(ptr, len);
    const json = readPackedJson(this.exports, packed);
    const parsed = JSON.parse(json) as Decision & { error?: string };
    if (parsed.error) {
      throw new Error(`basal_wasm decide: ${parsed.error}`);
    }
    return parsed;
  }

  outcome(req: OutcomeRequest): boolean {
    this.ensureOpen();
    const big = BigInt(req.trace_id);
    const lo = Number(big & 0xffff_ffffn);
    const hi = Number((big >> 32n) & 0xffff_ffffn);
    const terminal = req.terminal === false ? 0 : 1;
    const catastrophic = req.catastrophic ? 1 : 0;
    const rc = this.exports.wasm_outcome(
      this.handle,
      lo,
      hi,
      req.reward,
      terminal,
      catastrophic,
    );
    if (rc < 0) {
      throw new Error("basal_wasm outcome failed");
    }
    return rc === 1;
  }

  bumpVersion(entityId: string): number {
    this.ensureOpen();
    const { ptr, len } = writeUtf8(this.exports, entityId);
    const ver = this.exports.wasm_bump_version(this.handle, ptr, len);
    this.exports.wasm_free(ptr, len);
    if (ver < 0) {
      throw new Error("basal_wasm bumpVersion failed");
    }
    return ver;
  }

  auditOpe(): OpeReport {
    this.ensureOpen();
    const packed = this.exports.wasm_audit_ope_json(this.handle);
    return JSON.parse(readPackedJson(this.exports, packed)) as OpeReport;
  }

  stats(): EngineStats {
    this.ensureOpen();
    const packed = this.exports.wasm_stats_json(this.handle);
    return JSON.parse(readPackedJson(this.exports, packed)) as EngineStats;
  }

  close(): void {
    if (this.handle !== 0) {
      this.exports.wasm_engine_free(this.handle);
      this.handle = 0;
    }
  }

  private ensureOpen(): void {
    if (this.handle === 0) {
      throw new Error("BasalWasmEngine has already been closed");
    }
  }
}

function writeUtf8(exports: BasalWasmExports, text: string): { ptr: number; len: number } {
  const bytes = encoder.encode(text);
  if (bytes.length === 0) {
    return { ptr: 0, len: 0 };
  }
  const ptr = exports.wasm_alloc(bytes.length);
  new Uint8Array(exports.memory.buffer, ptr, bytes.length).set(bytes);
  return { ptr, len: bytes.length };
}

function readPackedJson(exports: BasalWasmExports, packed: bigint): string {
  const ptr = Number((packed >> 32n) & 0xffff_ffffn);
  const len = Number(packed & 0xffff_ffffn);
  if (ptr === 0 || len === 0) {
    return "{}";
  }
  const slice = new Uint8Array(exports.memory.buffer, ptr, len);
  const text = decoder.decode(slice);
  exports.wasm_free(ptr, len);
  return text;
}
