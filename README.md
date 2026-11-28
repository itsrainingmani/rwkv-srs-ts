# rwkv-srs-ts

Zero-dependency TypeScript + WebAssembly SIMD/FMA inference port of **RWKV-P V1** for spaced repetition scheduling. Runs identically in **Node.js**, **Cloudflare Workers / Durable Objects**, and browsers—with a pure TypeScript fallback and verified numerical parity against the upstream `rwkv-srs` Rust/PyTorch oracle.

## Headline Results (1,000-Card Collection, Single Thread)

- **34.1× faster** than the initial naive TypeScript port (**3210.6 ms → 94.20 ms** to rank 1,000 cards).
- **44% less recurrent state RAM** (**66.72 MB → 37.42 MB**) via compact per-row INT16 Card/Note state storage, keeping multi-thousand-card learners safely inside Cloudflare Durable Object's 128 MB heap cap.
- **Exact scheduling fidelity:** max probability error `2.12e-6` vs. the `rwkv-srs` F32 oracle, **Top-10 overlap 10/10**, and **Kendall `τ = 1.0000`**.
- **vs. native Rust `rwkv-srs` (1 thread):** `wasm-fma-compact` ranks 1,000 cards in **94.20 ms** vs. **184.4 ms** (`oracle`) and **288.2 ms** (`fast`, Python-binding overhead included; `PredictionBatch` packed: **292.2 ms**).

---

## Optimization Ablation Ladder

Every rung below was measured sequentially on the same machine, same pinned deterministic workload, and same commit—generated directly from [`bench/results.json`](bench/results.json) via `npm run bench && npm run bench:readme`.

### 1,000 Cards / 1,000 Reviews

| Implementation | Replay (1000 reviews) | Rank 1000 cards (median / p95) | Single query | State RAM | Max `|Δp|` vs oracle | Kendall `τ` | Speedup vs naive |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure TS (naive scalar, no algebra/arena)** | 3252.1 ms | 3210.6 ms / 3210.6 ms | 3.27 ms | 66.72 MB | `4.94e-7` | 1.0000 | **1.0×** |
| **Pure TS (packed8 + algebraic readout + scratch arena)** | 1864.5 ms | 1620.8 ms / 1623.3 ms | 1.61 ms | 66.72 MB | `5.19e-7` | 1.0000 | **2.0×** |
| **WASM SIMD128 single-step (F32 state, no batch GEMM)** | 234.0 ms | 170.8 ms / 173.7 ms | 0.16 ms | 66.72 MB | `2.68e-7` | 1.0000 | **18.8×** |
| **WASM SIMD128 batched GEMM + fast_exp4 (F32 state)** | 163.3 ms | 134.7 ms / 138.6 ms | 0.17 ms | 66.72 MB | `2.68e-7` | 1.0000 | **23.8×** |
| **WASM Relaxed-SIMD FMA + batched GEMM (F32 state)** | 123.1 ms | 93.74 ms / 96.93 ms | 0.21 ms | 66.72 MB | `3.04e-7` | 1.0000 | **34.2×** |
| **WASM Relaxed-SIMD FMA + compact INT16 Card/Note state** | 111.0 ms | 94.20 ms / 96.44 ms | 0.18 ms | 37.42 MB | `2.12e-6` | 1.0000 | **34.1×** |
| *Native Rust rwkv-srs (cpu_mode='oracle', 1 thread)* | 1781.3 ms | 184.4 ms / 197.0 ms | 0.74 ms | — | `0` | 1.0000 | *17.4×* |
| *Native Rust rwkv-srs (cpu_mode='fast', 1 thread)* | 147.9 ms | 288.2 ms / 318.1 ms | 0.32 ms | — | `3.43e-4` | 0.9993 | *11.1×* |

### 100 Cards / 300 Reviews

| Implementation | Replay (300 reviews) | Rank 100 cards (median / p95) | Single query | State RAM | Max `|Δp|` vs oracle | Kendall `τ` | Speedup vs naive |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure TS (naive scalar, no algebra/arena)** | 1002.4 ms | 314.0 ms / 315.7 ms | 3.05 ms | 6.96 MB | `9.71e-8` | 1.0000 | **1.0×** |
| **Pure TS (packed8 + algebraic readout + scratch arena)** | 588.9 ms | 160.2 ms / 161.2 ms | 1.67 ms | 6.96 MB | `8.33e-8` | 1.0000 | **2.0×** |
| **WASM SIMD128 single-step (F32 state, no batch GEMM)** | 60.86 ms | 17.44 ms / 18.36 ms | 0.17 ms | 6.96 MB | `9.83e-8` | 1.0000 | **18.0×** |
| **WASM SIMD128 batched GEMM + fast_exp4 (F32 state)** | 48.01 ms | 13.36 ms / 13.64 ms | 0.17 ms | 6.96 MB | `9.83e-8` | 1.0000 | **23.5×** |
| **WASM Relaxed-SIMD FMA + batched GEMM (F32 state)** | 35.39 ms | 9.27 ms / 9.38 ms | 0.21 ms | 6.96 MB | `1.11e-7` | 1.0000 | **33.9×** |
| **WASM Relaxed-SIMD FMA + compact INT16 Card/Note state** | 32.85 ms | 9.49 ms / 10.00 ms | 0.18 ms | 4.03 MB | `1.12e-6` | 1.0000 | **33.1×** |
| *Native Rust rwkv-srs (cpu_mode='oracle', 1 thread)* | 513.4 ms | 21.68 ms / 22.03 ms | 0.73 ms | — | `0` | 1.0000 | *14.5×* |
| *Native Rust rwkv-srs (cpu_mode='fast', 1 thread)* | 45.40 ms | 29.42 ms / 30.61 ms | 0.30 ms | — | `5.53e-5` | 0.9988 | *10.7×* |

---

## How Each Optimization Worked

### 1. Algorithmic WKV Readout + Scratch Arena + Packed-8 Weights (`ts-naive` → `ts-optimized`: **2.0×**)
- **Distributive query readout (`algebra: true`):** Scoring a candidate card only needs `y = S' · r` without retaining the updated `32×32` per-head state matrix `S'`. Distributing the dot product across the rank-1 update avoids allocating and writing 4,096 floats per block during `predict()`.
- **Reusable scratch arena (`scratch: true`):** Eliminates thousands of short-lived `Float32Array` allocations per forward pass so V8 stays out of GC.
- **Packed-8 weight layout (`kernel: "packed8"`):** Transposes strips of 8 output rows contiguously in memory so each input scalar `x[j]` is reused across 8 FMA-style accumulations per load instead of striding across rows.

### 2. Single-Call Static WASM SIMD128 Engine (`ts-optimized` → `wasm-simd-single`: **9.5×**)
- Moved the entire 16-block RWKV-P V1 forward pass (`wasm/model.c`) into a static C plan compiled to `wasm32-wasi` with `-msimd128`.
- Eliminated JS↔WASM boundary chatter (one call per item, zero host callbacks during inference) and packed weights in groups of 16 output channels (`RWKV_KERNEL=3`) so 4 `v128` accumulators stream sequentially from L1/L2 cache.
- TypeScript retains exact V1 feature extraction, deterministic `MT19937` (seed `5489`) identity encodings, and stream bindings.

### 3. Layer-by-Layer Batched GEMM + Shared-State Readout + Vectorized `fast_exp4` (`wasm-simd-single` → `wasm-simd-batch`: **1.3×**)
- **Batched GEMM (`predict_batch` / `retain_batch`, `MAX_BATCH=32`):** Processes up to 32 candidates layer-by-layer (`4` batch items × `16` output rows per weight load in `gemm_packed16`), turning memory-bound GEMV into L1-resident GEMM with 4× weight reuse. For chronological `retainMany()`, intra-batch dependencies (`prevIdx`) preserve bit-exact equivalence with sequential `retain()` (`0.0` diff).
- **Shared-state WKV readout (`wkv_read_f32_shared`):** For Preset, Global, and single-deck batches where all items share the same `S` matrix, loads each `S` row once across 4 batch items.
- **SIMD transcendental approximation (`RWKV_FAST_EXP`):** Replaces scalar libm `expf`/`tanhf` calls with a degree-7 range-reduced Taylor polynomial (`fast_exp4`, `fast_sig4`, `fast_tanh4`, `decay_vec`) accurate to ~1 ULP in F32.
- **Zero-allocation feature extraction (`src/features.ts`):** Writes 92-dim features directly into a caller-provided `Float32Array` (`makeInto`), caches day-level trig tables, and peeks read-only `MT19937` draws without cloning the 624-word PRNG state on unseen queries.

### 4. WebAssembly Relaxed-SIMD FMA (`wasm-simd-batch` → `wasm-fma-f32`: **1.4×**)
- V8 CPU profiling showed `gemm_packed16` consumed **73.8%** of total `predictMany` time.
- Enabling `-mrelaxed-simd -DRWKV_FMA` replaces separate `f32x4.mul` + `f32x4.add` pairs with single-instruction `f32x4.relaxed_madd` (`532` FMA ops emitted), cutting 1,000-card ranking from **134.7 ms → 93.74 ms** while keeping F32 parity tight (`max |Δp| = 3.04e-7`, `τ = 1.0000`).

### 5. Compact Per-Row INT16 Card/Note State + Single-Grow Hydration (`wasm-fma-f32` → `wasm-fma-compact`: **-44% RAM**)
- Card (module 0, 3 blocks) and Note (module 2, 2 blocks) dominate memory as a collection grows; Deck, Preset, and Global have tiny entity counts and remain F32.
- Quantizing each 32-element WKV matrix row symmetrically to `int16_t` with a per-row F32 scale (`17,408 B → 9,728 B` per block) cuts total state memory by **44%** (**66.72 MB → 37.42 MB** at 1,000 cards) with negligible drift (`max |Δp| = 2.12e-6`, `τ = 1.0000`) and matches F32 speed.
- `WASMModel.restoreBindings()` allocates the entire restored state in one contiguous `memory.grow` call, and `stateSlice()` / `validateState()` enable zero-copy streaming checkpoint hydration directly into WASM linear memory.

---

## Checked-in WASM Artifacts & Runtime Compatibility

| Module | Size | Total SIMD ops | Relaxed FMA ops | Runtime Requirement | SHA-256 (prefix) |
|---|---:|---:|---:|---|---|
| `wasm/model-simd.wasm` | 46,340 B | 3,487 | 0 | Standard SIMD128 (Node 18/20+, V8, JSC/Safari, SpiderMonkey, Workers) | `93fa3779477a` |
| `wasm/model-fma.wasm` | 44,057 B | 2,875 | 532 | Relaxed SIMD (Node 22+, Chrome 114+, Cloudflare Workers; Node 20 needs `--experimental-relaxed-simd`) | `b50ffbd0b0be` |
| `wasm/model-rows.wasm` | 56,925 B | 4,105 | 0 | Standard SIMD128 (Node 18/20+, V8, JSC/Safari, SpiderMonkey, Workers) | `99c6e7c940e0` |

- **Use `wasm/model-fma.wasm`** on **Node.js 22+** (or Node 20 with `--experimental-relaxed-simd`), **Cloudflare Workers / `workerd`**, and **Chromium 114+** (fastest, verified in `test/workerd-smoke.mjs`).
- **Use `wasm/model-simd.wasm`** on **Node.js 20** (unflagged) or where WebAssembly Relaxed SIMD is unavailable (e.g. Safari/WebKit or older engines).
- **Omit `wasm`** to run the zero-dependency pure TypeScript fallback (`NeuralModel`).

---

## Quick Start

```sh
npm install
npm run fetch-model   # downloads pinned model.safetensors (11.1 MB) and verifies SHA-256
npm run check         # strict TypeScript typecheck
npm test              # oracle parity, batch==seq, checkpoint round-trip, workerd smoke test
npm run bench         # re-run the full ablation ladder → bench/results.json
```

### Node.js Example

```ts
import { readFileSync } from "node:fs";
import { RWKV, loadWeights } from "rwkv-srs-ts";

const raw = readFileSync("models/model.safetensors");
const weights = loadWeights(
  raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
);
const wasm = new WebAssembly.Module(
  readFileSync("node_modules/rwkv-srs-ts/wasm/model-fma.wasm"),
);

const learner = new RWKV(weights, { wasm, stateStorage: "compact" });

// Bulk replay historical answers chronologically
learner.retainMany(historyRows);

// Score all candidate cards in a single batched pass
const recallProbabilities = learner.predictMany(candidateQueries);
```

### Cloudflare Workers / Durable Objects

Import the WASM artifact statically so `workerd` pre-compiles it at deploy time:

```ts
import wasm from "rwkv-srs-ts/wasm/model-fma.wasm";
import { RWKV, WASMModel, loadWeights } from "rwkv-srs-ts";

const weights = loadWeights(safetensorsBuffer);
const backend = new WASMModel(wasm, weights, {
  maxStateBytes: 88 * 1024 * 1024,
  stateStorage: "compact",
});
const learner = new RWKV(weights, { neuralBackend: backend });
```

---

## Benchmark Environment & Provenance

- **CPU:** Apple M2 Pro (12 cores, `arm64`)
- **OS:** `darwin 24.6.0`
- **Node / V8:** `v24.22.3` (V8 `13.6.233.17-node.63`)
- **Zig compiler:** `0.12.0` (rebuild via `npm run build:wasm`)
- **Cloudflare `workerd`:** `1.20261128.1`
- **Model fixture SHA-256:** `fa35cd87ee3589ad7457d54f844c90cb94d19d56e5104df04aa5fb0dcf28c4e9` (11,112,152 bytes, never committed; fetched via `npm run fetch-model`)
- **Raw data:** [`bench/results.json`](bench/results.json) (generated `2026-11-28T06:29:20.097Z`)
- **Licenses & upstream attribution:** See [`wasm/NOTICE.md`](wasm/NOTICE.md) and [`wasm/licenses/`](wasm/licenses/).
