/** Inspect compiled WASM binaries: size, SHA-256, imports, SIMD/FMA opcode counts. */
import { createHash } from "node:crypto";
import fs from "node:fs";

const SIMD_NAMES = {
  0: "v128.load",
  11: "v128.store",
  12: "v128.const",
  13: "i8x16.shuffle",
  19: "f32x4.splat",
  167: "i32x4.extend_low_i16x8_s",
  168: "i32x4.extend_high_i16x8_s",
  228: "f32x4.add",
  229: "f32x4.sub",
  230: "f32x4.mul",
  231: "f32x4.div",
  248: "i32x4.trunc_sat_f32x4_s",
  250: "f32x4.convert_i32x4_s",
  261: "f32x4.relaxed_madd",
  262: "f32x4.relaxed_nmadd",
};

export function inspectWasm(filePath) {
  const buf = fs.readFileSync(filePath);
  let pos = 8;
  const readUleb = () => {
    let r = 0, s = 0;
    while (true) {
      const b = buf[pos++];
      r |= (b & 0x7f) << s;
      if ((b & 0x80) === 0) return r >>> 0;
      s += 7;
    }
  };
  const readSleb = () => {
    let b;
    do { b = buf[pos++]; } while (b & 0x80);
  };
  const imports = [];
  const bodies = [];
  while (pos < buf.length) {
    const id = buf[pos++];
    const size = readUleb();
    const end = pos + size;
    if (id === 2) {
      const n = readUleb();
      for (let i = 0; i < n; i++) {
        const ml = readUleb(); const mod = buf.subarray(pos, pos + ml).toString("utf8"); pos += ml;
        const nl = readUleb(); const name = buf.subarray(pos, pos + nl).toString("utf8"); pos += nl;
        const kind = buf[pos++];
        if (kind === 0) { readUleb(); imports.push(`${mod}.${name}`); }
        else if (kind === 1) { pos++; const fl = buf[pos++]; readUleb(); if (fl & 1) readUleb(); }
        else if (kind === 2) { const fl = buf[pos++]; readUleb(); if (fl & 1) readUleb(); }
        else if (kind === 3) { pos += 2; }
      }
    } else if (id === 10) {
      const n = readUleb();
      for (let i = 0; i < n; i++) {
        const bs = readUleb();
        bodies.push([pos, pos + bs]);
        pos += bs;
      }
    }
    pos = end;
  }
  let simdOps = 0, fmaOps = 0, f32x4Mul = 0, f32x4Add = 0, v128Load = 0, v128Store = 0;
  for (const [start, end] of bodies) {
    pos = start;
    const lg = readUleb();
    for (let g = 0; g < lg; g++) { readUleb(); pos++; }
    while (pos < end) {
      const op = buf[pos++];
      if (op === 0x02 || op === 0x03 || op === 0x04) readSleb();
      else if (op === 0x0c || op === 0x0d) readUleb();
      else if (op === 0x0e) { const n = readUleb(); for (let k = 0; k <= n; k++) readUleb(); }
      else if (op === 0x10) readUleb();
      else if (op === 0x11) { readUleb(); readUleb(); }
      else if (op === 0x1c) { pos += readUleb(); }
      else if (op >= 0x20 && op <= 0x24) readUleb();
      else if (op >= 0x28 && op <= 0x3e) { readUleb(); readUleb(); }
      else if (op === 0x3f || op === 0x40) readUleb();
      else if (op === 0x41 || op === 0x42) readSleb();
      else if (op === 0x43) pos += 4;
      else if (op === 0x44) pos += 8;
      else if (op === 0xfc) {
        const sub = readUleb();
        if (sub === 8 || sub === 10 || sub === 12 || sub === 14) { readUleb(); readUleb(); }
        else if (sub === 9 || sub === 11 || sub === 13 || (sub >= 15 && sub <= 17)) readUleb();
      } else if (op === 0xfd) {
        const sub = readUleb();
        simdOps++;
        if (sub === 261 || sub === 262) fmaOps++;
        else if (sub === 230) f32x4Mul++;
        else if (sub === 228) f32x4Add++;
        else if (sub === 0) v128Load++;
        else if (sub === 11) v128Store++;
        if (sub <= 11 || sub === 92 || sub === 93) { readUleb(); readUleb(); }
        else if (sub === 12 || sub === 13) pos += 16;
        else if (sub >= 21 && sub <= 34) pos += 1;
        else if (sub >= 84 && sub <= 91) { readUleb(); readUleb(); pos += 1; }
      }
    }
  }
  return {
    file: filePath,
    bytes: buf.byteLength,
    sha256: createHash("sha256").update(buf).digest("hex"),
    imports,
    functions: bodies.length,
    simdOps,
    fmaOps,
    f32x4Mul,
    f32x4Add,
    v128Load,
    v128Store,
    usesRelaxedSimd: fmaOps > 0,
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const files = process.argv.slice(2);
  const targets = files.length
    ? files
    : ["wasm/model-simd.wasm", "wasm/model-fma.wasm", "wasm/model-rows.wasm"];
  console.log(JSON.stringify(targets.map(inspectWasm), null, 2));
}
