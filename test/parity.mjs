/**
 * Numerical parity, batch/sequential equivalence, snapshot round-trip, and capacity tests.
 * Runs cleanly on a fresh clone with zero external Python dependency by checking against
 * the pinned rwkv_srs oracle fixture in test/fixtures/oracle-100.json.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import {
  RWKV,
  WASMModel,
  loadWeights,
  snapshotFeatures,
  restoreFeatures,
} from "../dist/index.js";
import { ensureModel } from "../scripts/fetch-model.mjs";

function makeWorkload(cards, count) {
  const last = new Map();
  const rows = [];
  const ratings = [3, 3, 1, 2, 4, 3, 3];
  for (let i = 0; i < count; i++) {
    const cid = ((i * 37) % cards) + 1;
    const day = Math.floor(i / Math.max(cards, 20));
    const at = day * 86400 + (i % Math.max(cards, 20)) * 59;
    const prior = last.get(cid);
    rows.push({
      review_id: 1700000000000 + at * 1000,
      card_id: cid,
      note_id: Math.floor((cid + 1) / 2),
      deck_id: 1 + (cid % 3),
      preset_id: 1,
      day_offset: day,
      elapsed_days: prior ? day - prior[0] : -1,
      elapsed_seconds: prior ? at - prior[1] : -1,
      rating: ratings[i % 7],
      duration: 1500 + ((i * 379) % 10000),
      state: prior ? 2 : 0,
    });
    last.set(cid, [day, at]);
  }
  const now = Math.floor(count / Math.max(cards, 20)) * 86400 + 40000;
  const queries = [];
  for (let c = 1; c <= cards; c++) {
    const prior = last.get(c);
    queries.push({
      review_id: 1700000000000 + now * 1000,
      card_id: c,
      note_id: Math.floor((c + 1) / 2),
      deck_id: 1 + (c % 3),
      preset_id: 1,
      day_offset: Math.floor(now / 86400),
      elapsed_days: prior ? Math.floor(now / 86400) - prior[0] : -1,
      elapsed_seconds: prior ? now - prior[1] : -1,
    });
  }
  return { rows, queries };
}

function compare(a, b) {
  let maxAbs = 0;
  for (let i = 0; i < a.length; i++) maxAbs = Math.max(maxAbs, Math.abs(a[i] - b[i]));
  const orderA = a.map((p, i) => [p, i]).sort((x, y) => x[0] - y[0]).map((x) => x[1]);
  const orderB = b.map((p, i) => [p, i]).sort((x, y) => x[0] - y[0]).map((x) => x[1]);
  return { maxAbs, top1Match: orderA[0] === orderB[0], exactOrder: orderA.every((v, i) => v === orderB[i]) };
}

const modelInfo = await ensureModel();
const raw = fs.readFileSync(modelInfo.path);
const weights = loadWeights(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
const oracle = JSON.parse(fs.readFileSync("test/fixtures/oracle-100.json", "utf8"));
const { rows, queries } = makeWorkload(oracle.cards, oracle.reviews);

const simdMod = new WebAssembly.Module(fs.readFileSync("wasm/model-simd.wasm"));
const rowsMod = new WebAssembly.Module(fs.readFileSync("wasm/model-rows.wasm"));
let fmaMod = null;
try {
  fmaMod = new WebAssembly.Module(fs.readFileSync("wasm/model-fma.wasm"));
} catch (error) {
  const major = Number(process.versions.node.split(".")[0]);
  if (major >= 22) throw error;
}
const defaultMod = fmaMod ?? simdMod;

// 1. Pure-TS optimized vs rwkv-srs oracle
const tsLearner = new RWKV(weights, { kernel: "packed8", algebra: true, scratch: true });
tsLearner.retainMany(rows);
const tsPreds = tsLearner.predictMany(queries);
const tsCmp = compare(tsPreds, oracle.predictions);
assert.ok(tsCmp.maxAbs < 1e-6, `Pure TS error too large: ${tsCmp.maxAbs}`);
assert.equal(tsCmp.exactOrder, true, "Pure TS ranking diverged from oracle");

// 2. All WASM variants (F32 + compact) vs oracle AND batch === sequential bit-identity
const summary = { tsMaxAbs: tsCmp.maxAbs, nodeVersion: process.version, fmaTestedInNode: Boolean(fmaMod) };
const variants = [
  ["simd-f32", simdMod, "f32", 1e-6],
  ["simd-compact", simdMod, "compact", 2e-5],
  ["rows-f32", rowsMod, "f32", 1e-6],
];
if (fmaMod) {
  variants.push(
    ["fma-f32", fmaMod, "f32", 1e-6],
    ["fma-compact", fmaMod, "compact", 2e-5],
  );
}
for (const [name, mod, storage, tol] of variants) {
  const batch = new RWKV(weights, { wasm: mod, stateStorage: storage });
  batch.retainMany(rows);
  const batchPreds = batch.predictMany(queries);

  const seq = new RWKV(weights, { wasm: mod, stateStorage: storage });
  for (const r of rows) seq.retain(r);
  const seqPreds = queries.map((q) => seq.predict(q));

  const bsCmp = compare(batchPreds, seqPreds);
  assert.equal(bsCmp.maxAbs, 0, `${name}: batched != sequential (${bsCmp.maxAbs})`);

  const oCmp = compare(batchPreds, oracle.predictions);
  assert.ok(oCmp.maxAbs < tol, `${name}: oracle error ${oCmp.maxAbs} >= ${tol}`);
  assert.equal(oCmp.top1Match, true, `${name}: top-1 card diverged from oracle`);
  summary[name] = { maxAbs: oCmp.maxAbs, exactOrder: oCmp.exactOrder, stateBytes: batch.neural.stateBytes() };
}

// 3. Mid-trace snapshot / zero-copy restore bit-identity (compact INT16)
const firstHalf = new RWKV(weights, {
  neuralBackend: new WASMModel(defaultMod, weights, { stateStorage: "compact" }),
});
firstHalf.retainMany(rows.slice(0, 150));
const featSnap = snapshotFeatures(firstHalf.features);
const firstBackend = firstHalf.neural;
const bindings = firstBackend.bindings();
const chunks = [...firstBackend.snapshotChunks()];

const restoredBackend = new WASMModel(defaultMod, weights, { stateStorage: "compact" });
restoredBackend.restoreBindings(bindings);
let ci = 0;
for (let m = 0; m < 5; m++) {
  for (const key of bindings[m]) {
    const slice = restoredBackend.stateSlice(m, key);
    slice.set(chunks[ci++]);
    restoredBackend.validateState(m, key);
  }
}
const restored = new RWKV(weights, { neuralBackend: restoredBackend });
restored.features = restoreFeatures(featSnap);
restored.retainMany(rows.slice(150));
const restoredPreds = restored.predictMany(queries);

const continuous = new RWKV(weights, { wasm: defaultMod, stateStorage: "compact" });
continuous.retainMany(rows);
const continuousPreds = continuous.predictMany(queries);
assert.equal(compare(restoredPreds, continuousPreds).maxAbs, 0, "Checkpoint restore drifted");

// 4. Atomic capacity guard leaves existing state intact on overflow
const tiny = new WASMModel(defaultMod, weights, { maxStateBytes: 1024 * 1024, stateStorage: "compact" });
const tinyLearner = new RWKV(weights, { neuralBackend: tiny });
tinyLearner.retain(rows[0]);
const beforeBytes = tiny.stateBytes();
assert.throws(() => tinyLearner.retainMany(rows), /RWKV_STATE_CAPACITY/);
assert.equal(tiny.stateBytes(), beforeBytes, "Capacity failure mutated stateBytes");

console.log(JSON.stringify({ ok: true, checkpointBitExact: true, atomicCapacity: true, ...summary }, null, 2));
