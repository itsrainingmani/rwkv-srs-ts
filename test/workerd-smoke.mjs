/** Smoke test both checked-in WASM modules inside Cloudflare's workerd runtime. */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "rwkv-workerd-smoke-"));
try {
  fs.copyFileSync("wasm/model-simd.wasm", path.join(dir, "model-simd.wasm"));
  fs.copyFileSync("wasm/model-fma.wasm", path.join(dir, "model-fma.wasm"));
  fs.copyFileSync("wasm/model-rows.wasm", path.join(dir, "model-rows.wasm"));

  fs.writeFileSync(
    path.join(dir, "worker.js"),
    `
import simdMod from "./model-simd.wasm";
import fmaMod from "./model-fma.wasm";
import rowsMod from "./model-rows.wasm";

function boot(mod, expectedLayout) {
  let instance;
  instance = new WebAssembly.Instance(mod, {
    wasi_snapshot_preview1: {
      random_get(ptr, size) {
        crypto.getRandomValues(new Uint8Array(instance.exports.memory.buffer, ptr, size));
        return 0;
      },
    },
  });
  instance.exports._initialize?.();
  const s = instance.exports.sigmoid_test(0.5);
  const expected = 1 / (1 + Math.exp(-0.5));
  if (!Number.isFinite(s) || Math.abs(s - expected) > 1e-6) {
    throw new Error("Bad sigmoid_test: " + s);
  }
  if (instance.exports.layout() !== expectedLayout) {
    throw new Error("Unexpected layout: " + instance.exports.layout());
  }
  if (instance.exports.max_batch() !== 32) {
    throw new Error("Unexpected max_batch: " + instance.exports.max_batch());
  }
  return { layout: instance.exports.layout(), f32Stride: instance.exports.state_stride(0), compactStride: instance.exports.state_stride(1) };
}

export default {
  async test() {
    const out = {
      simd: boot(simdMod, 16),
      fma: boot(fmaMod, 16),
      rows: boot(rowsMod, 0),
    };
    console.log("WORKERD_SMOKE_OK " + JSON.stringify(out));
  },
};
`,
  );

  fs.writeFileSync(
    path.join(dir, "config.capnp"),
    `
using Workerd = import "/workerd/workerd.capnp";
const config :Workerd.Config = (
  services = [ (name = "main", worker = .worker) ],
);
const worker :Workerd.Worker = (
  compatibilityDate = "2026-11-27",
  modules = [
    (name = "worker.js", esModule = embed "worker.js"),
    (name = "model-simd.wasm", wasm = embed "model-simd.wasm"),
    (name = "model-fma.wasm", wasm = embed "model-fma.wasm"),
    (name = "model-rows.wasm", wasm = embed "model-rows.wasm"),
  ],
);
`,
  );

  const out = execFileSync(
    path.resolve("node_modules/.bin/workerd"),
    ["test", path.join(dir, "config.capnp")],
    { encoding: "utf8" },
  );
  assert.ok(out.includes("WORKERD_SMOKE_OK"), out);
  console.log(out.trim());
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}
