/** Download the pinned RWKV-P V1 safetensors fixture and verify its SHA-256. */
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export const MODEL_URL =
  "https://raw.githubusercontent.com/zaguk/rwkv-srs/main/tests/fixtures/models/RWKV_trained_on_101_4999.safetensors";
export const MODEL_SHA256 =
  "fa35cd87ee3589ad7457d54f844c90cb94d19d56e5104df04aa5fb0dcf28c4e9";
export const MODEL_BYTES = 11_112_152;
export const MODEL_PATH = path.resolve(
  process.env.RWKV_MODEL || "models/model.safetensors",
);

const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");

export async function ensureModel(dest = MODEL_PATH) {
  if (fs.existsSync(dest)) {
    const existing = fs.readFileSync(dest);
    if (existing.byteLength === MODEL_BYTES && sha256(existing) === MODEL_SHA256) {
      return { path: dest, bytes: existing.byteLength, sha256: MODEL_SHA256, cached: true };
    }
    throw new Error(
      `Existing file at ${dest} failed SHA-256 verification (expected ${MODEL_SHA256}). Remove it and re-run.`,
    );
  }
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const res = await fetch(MODEL_URL, { signal: AbortSignal.timeout(60_000) });
  if (!res.ok) throw new Error(`Model download failed (${res.status} ${res.statusText})`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.byteLength !== MODEL_BYTES) {
    throw new Error(`Unexpected model size: got ${buf.byteLength}, expected ${MODEL_BYTES}`);
  }
  const actual = sha256(buf);
  if (actual !== MODEL_SHA256) {
    throw new Error(`Model SHA-256 mismatch: got ${actual}, expected ${MODEL_SHA256}`);
  }
  const tmp = dest + ".tmp";
  fs.writeFileSync(tmp, buf);
  fs.renameSync(tmp, dest);
  return { path: dest, bytes: buf.byteLength, sha256: actual, cached: false };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const info = await ensureModel();
  console.log(JSON.stringify(info));
}
