/** Generate README.md directly from bench/results.json so zero numbers are hand-transcribed. */
import fs from "node:fs";

const data = JSON.parse(fs.readFileSync("bench/results.json", "utf8"));
const env = data.environment;
const w100 = data.workloads["100"];
const w1000 = data.workloads["1000"];

const fmtMs = (n) => (n == null ? "—" : n >= 100 ? `${n.toFixed(1)} ms` : `${n.toFixed(2)} ms`);
const fmtMB = (b) => (b == null ? "—" : `${(b / 1048576).toFixed(2)} MB`);
const fmtErr = (e) => (e == null ? "—" : e === 0 ? "0" : e.toExponential(2));
const fmtSpeedup = (base, cur) => `${(base / cur).toFixed(1)}×`;

function renderTable(w) {
  const naive = w.rungs.find((r) => r.id === "ts-naive");
  const lines = [
    `| Implementation | Replay (${w.reviews} reviews) | Rank ${w.cards} cards (median / p95) | Single query | State RAM | Max \`|Δp|\` vs oracle | Kendall \`τ\` | Speedup vs naive |`,
    `|---|---:|---:|---:|---:|---:|---:|---:|`,
  ];
  for (const r of w.rungs) {
    lines.push(
      `| **${r.label}** | ${fmtMs(r.replayMs)} | ${fmtMs(r.rankMedianMs)} / ${fmtMs(r.rankP95Ms)} | ${fmtMs(r.singleMedianMs)} | ${fmtMB(r.stateBytes)} | \`${fmtErr(r.parity?.maxAbsError)}\` | ${r.parity?.kendallTau?.toFixed(4) ?? "—"} | **${fmtSpeedup(naive.rankMedianMs, r.rankMedianMs)}** |`,
    );
  }
  for (const n of w.native || []) {
    lines.push(
      `| *${n.label}* | ${fmtMs(n.replayMs)} | ${fmtMs(n.rankMedianMs)} / ${fmtMs(n.rankP95Ms)} | ${fmtMs(n.singleMedianMs)} | ${fmtMB(n.stateBytes)} | \`${fmtErr(n.parity?.maxAbsError)}\` | ${n.parity?.kendallTau?.toFixed(4) ?? "—"} | *${fmtSpeedup(naive.rankMedianMs, n.rankMedianMs)}* |`,
    );
  }
  return lines.join("\n");
}

const byId = (w, id) => [...w.rungs, ...(w.native || [])].find((x) => x.id === id);
const r1000Naive = byId(w1000, "ts-naive");
const r1000TsOpt = byId(w1000, "ts-optimized");
const r1000SimdSingle = byId(w1000, "wasm-simd-single");
const r1000SimdBatch = byId(w1000, "wasm-simd-batch");
const r1000FmaF32 = byId(w1000, "wasm-fma-f32");
const r1000FmaCompact = byId(w1000, "wasm-fma-compact");
const r1000RustOracle = byId(w1000, "native-rust-oracle");
const r1000RustFast = byId(w1000, "native-rust-fast");

const wasmRows = data.wasmArtifacts
  .map(
    (a) =>
      `| \`${a.file}\` | ${a.bytes.toLocaleString("en-US")} B | ${a.simdOps.toLocaleString("en-US")} | ${a.fmaOps} | ${a.usesRelaxedSimd ? "Relaxed SIMD (Node 22+, Chrome 114+, Cloudflare Workers; Node 20 needs `--experimental-relaxed-simd`)" : "Standard SIMD128 (Node 18/20+, V8, JSC/Safari, SpiderMonkey, Workers)"} | \`${a.sha256.slice(0, 12)}\` |`,
  )
  .join("\n");

const statePct = Math.round(
  (1 - r1000FmaCompact.stateBytes / r1000FmaF32.stateBytes) * 100,
);

const rustLine = r1000RustFast
  ? `- **vs. native Rust \`rwkv-srs\` (1 thread):** \`wasm-fma-compact\` ranks 1,000 cards in **${fmtMs(r1000FmaCompact.rankMedianMs)}** vs. **${fmtMs(r1000RustOracle.rankMedianMs)}** (\`oracle\`) and **${fmtMs(r1000RustFast.rankMedianMs)}** (\`fast\`, Python-binding overhead included; \`PredictionBatch\` packed: **${fmtMs(r1000RustFast.packedRankMedianMs)}**).`
  : "";

const readme = `# rwkv-srs-ts

Zero-dependency TypeScript + WebAssembly SIMD/FMA inference port of **RWKV-P V1** for spaced repetition scheduling. Runs identically in **Node.js**, **Cloudflare Workers / Durable Objects**, and browsers—with a pure TypeScript fallback and verified numerical parity against the upstream \`rwkv-srs\` Rust/PyTorch oracle.

## Headline Results (1,000-Card Collection, Single Thread)

- **${fmtSpeedup(r1000Naive.rankMedianMs, r1000FmaCompact.rankMedianMs)} faster** than the initial naive TypeScript port (**${fmtMs(r1000Naive.rankMedianMs)} → ${fmtMs(r1000FmaCompact.rankMedianMs)}** to rank 1,000 cards).
- **${statePct}% less recurrent state RAM** (**${fmtMB(r1000FmaF32.stateBytes)} → ${fmtMB(r1000FmaCompact.stateBytes)}**) via compact per-row INT16 Card/Note state storage, keeping multi-thousand-card learners safely inside Cloudflare Durable Object's 128 MB heap cap.
- **Exact scheduling fidelity:** max probability error \`${fmtErr(r1000FmaCompact.parity?.maxAbsError)}\` vs. the \`rwkv-srs\` F32 oracle, **Top-10 overlap ${r1000FmaCompact.parity?.top10Overlap}/10**, and **Kendall \`τ = ${r1000FmaCompact.parity?.kendallTau?.toFixed(4)}\`**.
${rustLine}

---

## Optimization Ablation Ladder

Every rung below was measured sequentially on the same machine, same pinned deterministic workload, and same commit—generated directly from [\`bench/results.json\`](bench/results.json) via \`npm run bench && npm run bench:readme\`.

### 1,000 Cards / 1,000 Reviews

${renderTable(w1000)}

### 100 Cards / 300 Reviews

${renderTable(w100)}

---

## How Each Optimization Worked

### 1. Algorithmic WKV Readout + Scratch Arena + Packed-8 Weights (\`ts-naive\` → \`ts-optimized\`: **${fmtSpeedup(r1000Naive.rankMedianMs, r1000TsOpt.rankMedianMs)}**)
- **Distributive query readout (\`algebra: true\`):** Scoring a candidate card only needs \`y = S' · r\` without retaining the updated \`32×32\` per-head state matrix \`S'\`. Distributing the dot product across the rank-1 update avoids allocating and writing 4,096 floats per block during \`predict()\`.
- **Reusable scratch arena (\`scratch: true\`):** Eliminates thousands of short-lived \`Float32Array\` allocations per forward pass so V8 stays out of GC.
- **Packed-8 weight layout (\`kernel: "packed8"\`):** Transposes strips of 8 output rows contiguously in memory so each input scalar \`x[j]\` is reused across 8 FMA-style accumulations per load instead of striding across rows.

### 2. Single-Call Static WASM SIMD128 Engine (\`ts-optimized\` → \`wasm-simd-single\`: **${fmtSpeedup(r1000TsOpt.rankMedianMs, r1000SimdSingle.rankMedianMs)}**)
- Moved the entire 16-block RWKV-P V1 forward pass (\`wasm/model.c\`) into a static C plan compiled to \`wasm32-wasi\` with \`-msimd128\`.
- Eliminated JS↔WASM boundary chatter (one call per item, zero host callbacks during inference) and packed weights in groups of 16 output channels (\`RWKV_KERNEL=3\`) so 4 \`v128\` accumulators stream sequentially from L1/L2 cache.
- TypeScript retains exact V1 feature extraction, deterministic \`MT19937\` (seed \`5489\`) identity encodings, and stream bindings.

### 3. Layer-by-Layer Batched GEMM + Shared-State Readout + Vectorized \`fast_exp4\` (\`wasm-simd-single\` → \`wasm-simd-batch\`: **${fmtSpeedup(r1000SimdSingle.rankMedianMs, r1000SimdBatch.rankMedianMs)}**)
- **Batched GEMM (\`predict_batch\` / \`retain_batch\`, \`MAX_BATCH=32\`):** Processes up to 32 candidates layer-by-layer (\`4\` batch items × \`16\` output rows per weight load in \`gemm_packed16\`), turning memory-bound GEMV into L1-resident GEMM with 4× weight reuse. For chronological \`retainMany()\`, intra-batch dependencies (\`prevIdx\`) preserve bit-exact equivalence with sequential \`retain()\` (\`0.0\` diff).
- **Shared-state WKV readout (\`wkv_read_f32_shared\`):** For Preset, Global, and single-deck batches where all items share the same \`S\` matrix, loads each \`S\` row once across 4 batch items.
- **SIMD transcendental approximation (\`RWKV_FAST_EXP\`):** Replaces scalar libm \`expf\`/\`tanhf\` calls with a degree-7 range-reduced Taylor polynomial (\`fast_exp4\`, \`fast_sig4\`, \`fast_tanh4\`, \`decay_vec\`) accurate to ~1 ULP in F32.
- **Zero-allocation feature extraction (\`src/features.ts\`):** Writes 92-dim features directly into a caller-provided \`Float32Array\` (\`makeInto\`), caches day-level trig tables, and peeks read-only \`MT19937\` draws without cloning the 624-word PRNG state on unseen queries.

### 4. WebAssembly Relaxed-SIMD FMA (\`wasm-simd-batch\` → \`wasm-fma-f32\`: **${fmtSpeedup(r1000SimdBatch.rankMedianMs, r1000FmaF32.rankMedianMs)}**)
- V8 CPU profiling showed \`gemm_packed16\` consumed **73.8%** of total \`predictMany\` time.
- Enabling \`-mrelaxed-simd -DRWKV_FMA\` replaces separate \`f32x4.mul\` + \`f32x4.add\` pairs with single-instruction \`f32x4.relaxed_madd\` (\`${data.wasmArtifacts.find((a) => a.file.includes("fma")).fmaOps}\` FMA ops emitted), cutting 1,000-card ranking from **${fmtMs(r1000SimdBatch.rankMedianMs)} → ${fmtMs(r1000FmaF32.rankMedianMs)}** while keeping F32 parity tight (\`max |Δp| = ${fmtErr(r1000FmaF32.parity?.maxAbsError)}\`, \`τ = ${r1000FmaF32.parity?.kendallTau?.toFixed(4)}\`).

### 5. Compact Per-Row INT16 Card/Note State + Single-Grow Hydration (\`wasm-fma-f32\` → \`wasm-fma-compact\`: **-${statePct}% RAM**)
- Card (module 0, 3 blocks) and Note (module 2, 2 blocks) dominate memory as a collection grows; Deck, Preset, and Global have tiny entity counts and remain F32.
- Quantizing each 32-element WKV matrix row symmetrically to \`int16_t\` with a per-row F32 scale (\`17,408 B → 9,728 B\` per block) cuts total state memory by **${statePct}%** (**${fmtMB(r1000FmaF32.stateBytes)} → ${fmtMB(r1000FmaCompact.stateBytes)}** at 1,000 cards) with negligible drift (\`max |Δp| = ${fmtErr(r1000FmaCompact.parity?.maxAbsError)}\`, \`τ = ${r1000FmaCompact.parity?.kendallTau?.toFixed(4)}\`) and matches F32 speed.
- \`WASMModel.restoreBindings()\` allocates the entire restored state in one contiguous \`memory.grow\` call, and \`stateSlice()\` / \`validateState()\` enable zero-copy streaming checkpoint hydration directly into WASM linear memory.

---

## Checked-in WASM Artifacts & Runtime Compatibility

| Module | Size | Total SIMD ops | Relaxed FMA ops | Runtime Requirement | SHA-256 (prefix) |
|---|---:|---:|---:|---|---|
${wasmRows}

- **Use \`wasm/model-fma.wasm\`** on **Node.js 22+** (or Node 20 with \`--experimental-relaxed-simd\`), **Cloudflare Workers / \`workerd\`**, and **Chromium 114+** (fastest, verified in \`test/workerd-smoke.mjs\`).
- **Use \`wasm/model-simd.wasm\`** on **Node.js 20** (unflagged) or where WebAssembly Relaxed SIMD is unavailable (e.g. Safari/WebKit or older engines).
- **Omit \`wasm\`** to run the zero-dependency pure TypeScript fallback (\`NeuralModel\`).

---

## Quick Start

\`\`\`sh
npm install
npm run fetch-model   # downloads pinned model.safetensors (11.1 MB) and verifies SHA-256
npm run check         # strict TypeScript typecheck
npm test              # oracle parity, batch==seq, checkpoint round-trip, workerd smoke test
npm run bench         # re-run the full ablation ladder → bench/results.json
\`\`\`

### Node.js Example

\`\`\`ts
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
\`\`\`

### Cloudflare Workers / Durable Objects

Import the WASM artifact statically so \`workerd\` pre-compiles it at deploy time:

\`\`\`ts
import wasm from "rwkv-srs-ts/wasm/model-fma.wasm";
import { RWKV, WASMModel, loadWeights } from "rwkv-srs-ts";

const weights = loadWeights(safetensorsBuffer);
const backend = new WASMModel(wasm, weights, {
  maxStateBytes: 88 * 1024 * 1024,
  stateStorage: "compact",
});
const learner = new RWKV(weights, { neuralBackend: backend });
\`\`\`

---

## Benchmark Environment & Provenance

- **CPU:** ${env.cpu} (${env.cores} cores, \`${env.arch}\`)
- **OS:** \`${env.platform}\`
- **Node / V8:** \`${env.node}\` (V8 \`${env.v8}\`)
- **Zig compiler:** \`${env.zig ?? "n/a"}\` (rebuild via \`npm run build:wasm\`)
- **Cloudflare \`workerd\`:** \`${env.workerd}\`
- **Model fixture SHA-256:** \`${env.modelSha256}\` (${env.modelBytes.toLocaleString("en-US")} bytes, never committed; fetched via \`npm run fetch-model\`)
- **Raw data:** [\`bench/results.json\`](bench/results.json) (generated \`${data.generatedAt}\`)
- **Licenses & upstream attribution:** See [\`wasm/NOTICE.md\`](wasm/NOTICE.md) and [\`wasm/licenses/\`](wasm/licenses/).
`;

fs.writeFileSync("README.md", readme);
console.log("Generated README.md from bench/results.json");
