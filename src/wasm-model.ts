/** Single-call and batched-GEMM SIMD neural backend; TypeScript retains V1 features and identity semantics. */
import type { Weights, NeuralBackend, StateStorage } from "./model.js";

type Exports = {
  memory: WebAssembly.Memory;
  allocate: (bytes: number) => number;
  heap_used: () => number;
  rewind_to: (pointer: number) => void;
  layout: () => number;
  max_batch: () => number;
  state_stride: (compact: number) => number;
  tensor: (
    id: number,
    w: number,
    b: number,
    rows: number,
    cols: number,
  ) => void;
  root: (field: number, id: number) => void;
  block: (block: number, field: number, id: number) => void;
  run: (
    features: number,
    oldState: number,
    newState: number,
    commit: number,
    compactMask: number,
  ) => number;
  predict_batch: (
    features: number,
    oldStates: number,
    outProbs: number,
    count: number,
    compactMask: number,
  ) => void;
  retain_batch: (
    features: number,
    oldStates: number,
    newStates: number,
    prevIdx: number,
    count: number,
    compactMask: number,
  ) => void;
  _initialize?: () => void;
};

const fields = [
  "time_mixer.layer_norm.weight",
  "time_mixer.rkvdag_lerp",
  "time_mixer.W_r.weight",
  "time_mixer.W_k.weight",
  "time_mixer.W_v.weight",
  "time_mixer.k_scale_linear.weight",
  "time_mixer.v_scale_linear.weight",
  "time_mixer.v_lora_simple.A.weight",
  "time_mixer.v_lora_simple.B_and_lamb.weight",
  "time_mixer.a_lora_simple.A.weight",
  "time_mixer.a_lora_simple.B_and_lamb.weight",
  "time_mixer.lora_A_g.weight",
  "time_mixer.lora_B_g.weight",
  "time_mixer.d_lora_mlp.A.weight",
  "time_mixer.d_lora_mlp.B_and_lamb.weight",
  "time_mixer.out_group_norm.weight",
  "time_mixer.bonus",
  "time_mixer.W_o.weight",
  "channel_mixer.layer_norm.weight",
  "channel_mixer.lerp_k",
  "channel_mixer.W_k.weight",
  "channel_mixer.W_v.weight",
];
export const MODULE_BLOCKS = [3, 4, 2, 3, 4] as const;
const STREAM_ID_INDEX = [0, 2, 1, 3] as const;
const ROOT_TENSORS = [
  "features2card.0.weight",
  "features2card.2.weight",
  "features2card.3.weight",
  "prehead_norm.weight",
  "head_p.0.weight",
  "p_linear.weight",
] as const;
/** Card (module 0) and Note (module 2) use per-row INT16; Deck/Preset/Global remain F32. */
const COMPACT_MASK = (1 << 0) | (1 << 2);

/** Validate the fixed C plan before exposing any model data to its stack buffers. */
function validateV1(weights: Weights) {
  if (weights.size > 1024) throw Error("Too many model tensors");
  const requireTensor = (name: string) => {
    const t = weights.get(name);
    if (!t) throw Error("Missing model tensor " + name);
    return t;
  };
  const shape = (name: string, expected: number[]) => {
    const t = requireTensor(name);
    if (
      t.shape.length !== expected.length ||
      expected.some((n, i) => t.shape[i] !== n) ||
      t.data.length !== expected.reduce((a, b) => a * b, 1)
    )
      throw Error("Unsupported V1 shape " + name);
  };
  const vector = (name: string, n: number) => {
    if (requireTensor(name).data.length !== n)
      throw Error("Unsupported V1 vector " + name);
  };
  const norm = (name: string, n: number) => {
    shape(name + ".weight", [n]);
    vector(name + ".bias", n);
  };
  const linear = (name: string, rows: number, cols: number) => {
    shape(name + ".weight", [rows, cols]);
    if (weights.has(name + ".bias")) vector(name + ".bias", rows);
  };
  const pair = (A: string, B: string) => {
    const rank = requireTensor(A + ".weight").shape[0]!;
    if (!Number.isInteger(rank) || rank < 4 || rank > 512 || rank % 4)
      throw Error("Unsupported V1 rank " + A);
    linear(A, rank, 128);
    linear(B, 128, rank);
  };
  linear("features2card.0", 512, 92);
  norm("features2card.2", 512);
  linear("features2card.3", 128, 512);
  norm("prehead_norm", 128);
  linear("head_p.0", 512, 128);
  linear("p_linear", 4, 512);
  for (let m = 0; m < 5; m++)
    for (let b = 0; b < MODULE_BLOCKS[m]!; b++) {
      const t = `rwkv_modules.${m}.blocks.${b}.time_mixer`,
        c = `rwkv_modules.${m}.blocks.${b}.channel_mixer`;
      norm(t + ".layer_norm", 128);
      vector(t + ".rkvdag_lerp", 1024);
      for (const name of ["W_r", "W_k", "W_v", "W_o"])
        linear(t + "." + name, 128, 128);
      for (const name of ["k_scale_linear", "v_scale_linear"])
        linear(t + "." + name, 4, 128);
      for (const name of ["v_lora_simple", "a_lora_simple", "d_lora_mlp"])
        pair(t + "." + name + ".A", t + "." + name + ".B_and_lamb");
      pair(t + ".lora_A_g", t + ".lora_B_g");
      norm(t + ".out_group_norm", 128);
      vector(t + ".bonus", 128);
      norm(c + ".layer_norm", 128);
      vector(c + ".lerp_k", 128);
      pair(c + ".W_k", c + ".W_v");
    }
}

function activeTensorNames(weights: Weights): string[] {
  const names = new Set<string>();
  const add = (name: string) => {
    names.add(name);
    if (name.endsWith(".weight")) {
      const bias = name.slice(0, -7) + ".bias";
      if (weights.has(bias)) names.add(bias);
    }
  };
  for (const name of ROOT_TENSORS) add(name);
  for (let m = 0; m < 5; m++)
    for (let b = 0; b < MODULE_BLOCKS[m]!; b++)
      for (const suffix of fields) {
        if (b === 0 && suffix.includes("v_lora_simple")) continue;
        add(`rwkv_modules.${m}.blocks.${b}.${suffix}`);
      }
  return [...names];
}

export class WASMModel implements NeuralBackend {
  readonly exports: Exports;
  readonly stateStorage: StateStorage;
  readonly compactMask: number;
  readonly f32Stride: number;
  readonly compactStride: number;
  private readonly maxBatch: number;
  private readonly featurePointer: number;
  private readonly oldPointer: number;
  private readonly newPointer: number;
  private readonly prevPointer: number;
  private readonly outPointer: number;
  private readonly stateStart: number;
  private readonly maxStateBytes: number;
  private featuresView!: Float32Array;
  private oldView!: Uint32Array;
  private newView!: Uint32Array;
  private prevView!: Int32Array;
  private outView!: Float64Array;
  private hostOld: Uint32Array;
  private hostNew: Uint32Array;
  private hostPrev: Int32Array;
  private moduleStates: Array<Map<string, number>> = [
    new Map(),
    new Map(),
    new Map(),
    new Map(),
  ];
  private globalState = 0;
  private totalStateBytes = 0;
  private chunkSeen = Array.from(
    { length: 4 },
    () => new Map<string, number>(),
  );
  private chunkAlloc = Array.from(
    { length: 4 },
    () => new Map<string, number>(),
  );

  constructor(
    module: WebAssembly.Module,
    weights: Weights,
    options: { maxStateBytes?: number; stateStorage?: StateStorage } = {},
  ) {
    this.maxStateBytes = options.maxStateBytes ?? Infinity;
    this.stateStorage = options.stateStorage ?? "f32";
    this.compactMask = this.stateStorage === "compact" ? COMPACT_MASK : 0;
    validateV1(weights);
    let instance: WebAssembly.Instance;
    instance = new WebAssembly.Instance(module, {
      wasi_snapshot_preview1: {
        random_get: (pointer: number, size: number) => {
          crypto.getRandomValues(
            new Uint8Array(
              (instance.exports.memory as WebAssembly.Memory).buffer,
              pointer,
              size,
            ),
          );
          return 0;
        },
      },
    });
    this.exports = instance.exports as unknown as Exports;
    this.exports._initialize?.();
    this.maxBatch = this.exports.max_batch();
    this.f32Stride = this.exports.state_stride(0);
    this.compactStride = this.exports.state_stride(1);

    // Upload only tensors actually referenced by the V1 immediate-probability plan.
    const usedNames = activeTensorNames(weights);
    const addresses = new Map<string, number>(),
      ids = new Map<string, number>();
    let total = 0;
    for (const name of usedNames) {
      const t = weights.get(name)!;
      total += (t.data.byteLength + 15) & ~15;
    }
    if (!Number.isSafeInteger(total) || total > 0x7fff0000)
      throw Error("Model is too large");
    let offset = this.allocate(total);
    const lanes = this.exports.layout();
    for (const name of usedNames) {
      const t = weights.get(name)!;
      addresses.set(name, offset);
      ids.set(name, ids.size);
      const dest = new Float32Array(
        this.exports.memory.buffer,
        offset,
        t.data.length,
      );
      if (
        lanes &&
        name.endsWith(".weight") &&
        t.shape.length === 2 &&
        t.shape[0]! % lanes === 0
      ) {
        const rows = t.shape[0]!,
          cols = t.shape[1]!;
        for (let row = 0; row < rows; row += lanes)
          for (let j = 0; j < cols; j++)
            for (let k = 0; k < lanes; k++)
              dest[((row / lanes) * cols + j) * lanes + k] =
                t.data[(row + k) * cols + j]!;
      } else dest.set(t.data);
      offset += (t.data.byteLength + 15) & ~15;
    }
    for (const name of usedNames) {
      const t = weights.get(name)!;
      const bias = name.endsWith(".weight")
        ? (addresses.get(name.slice(0, -7) + ".bias") ?? 0)
        : 0;
      this.exports.tensor(
        ids.get(name)!,
        addresses.get(name)!,
        bias,
        t.shape[0]!,
        t.shape[1] ?? 1,
      );
    }
    const id = (name: string) => {
      const value = ids.get(name);
      if (value === undefined) throw Error("Missing tensor " + name);
      return value;
    };
    for (const [field, name] of ROOT_TENSORS.entries())
      this.exports.root(field, id(name));
    let block = 0;
    for (let m = 0; m < 5; m++)
      for (let b = 0; b < MODULE_BLOCKS[m]!; b++, block++)
        for (const [field, suffix] of fields.entries()) {
          if (b === 0 && suffix.includes("v_lora_simple")) {
            this.exports.block(block, field, 0);
            continue;
          }
          this.exports.block(
            block,
            field,
            id(`rwkv_modules.${m}.blocks.${b}.${suffix}`),
          );
        }

    this.featurePointer = this.allocate(this.maxBatch * 92 * 4);
    this.oldPointer = this.allocate(this.maxBatch * 5 * 4);
    this.newPointer = this.allocate(this.maxBatch * 5 * 4);
    this.prevPointer = this.allocate(this.maxBatch * 5 * 4);
    this.outPointer = this.allocate(this.maxBatch * 8);
    this.hostOld = new Uint32Array(this.maxBatch * 5);
    this.hostNew = new Uint32Array(this.maxBatch * 5);
    this.hostPrev = new Int32Array(this.maxBatch * 5);
    this.stateStart = this.exports.heap_used();
    this.refresh();
  }

  moduleBlockBytes(m: number): number {
    return this.compactMask & (1 << m) ? this.compactStride : this.f32Stride;
  }

  moduleEntityBytes(m: number): number {
    return MODULE_BLOCKS[m]! * this.moduleBlockBytes(m);
  }

  private allocate(bytes: number) {
    const p = this.exports.allocate(bytes);
    if (!p) throw Error("WASM allocation failed");
    return p;
  }

  private refresh() {
    const buf = this.exports.memory.buffer;
    this.featuresView = new Float32Array(
      buf,
      this.featurePointer,
      this.maxBatch * 92,
    );
    this.oldView = new Uint32Array(buf, this.oldPointer, this.maxBatch * 5);
    this.newView = new Uint32Array(buf, this.newPointer, this.maxBatch * 5);
    this.prevView = new Int32Array(buf, this.prevPointer, this.maxBatch * 5);
    this.outView = new Float64Array(buf, this.outPointer, this.maxBatch);
  }

  private ensureViews() {
    if (this.featuresView.buffer !== this.exports.memory.buffer) this.refresh();
  }

  checkCapacity(idsList: readonly (readonly string[])[]) {
    if (this.maxStateBytes === Infinity) return;
    let needed = 0;
    const seen = [
      new Set<string>(),
      new Set<string>(),
      new Set<string>(),
      new Set<string>(),
    ];
    let needGlobal = !this.globalState && idsList.length > 0;
    for (let i = 0; i < idsList.length; i++) {
      const ids = idsList[i]!;
      for (let m = 0; m < 4; m++) {
        const key = ids[STREAM_ID_INDEX[m]!]!;
        if (!this.moduleStates[m]!.has(key) && !seen[m]!.has(key)) {
          seen[m]!.add(key);
          needed += this.moduleEntityBytes(m);
        }
      }
    }
    if (needGlobal) needed += this.moduleEntityBytes(4);
    if (this.totalStateBytes + needed > this.maxStateBytes)
      throw Error("RWKV_STATE_CAPACITY");
  }

  run(features: Float32Array, ids: readonly string[], commit = false) {
    const oldP = this.hostOld;
    const newP = this.hostNew;
    if (commit) {
      let needed = 0;
      for (let m = 0; m < 4; m++) {
        const key = ids[STREAM_ID_INDEX[m]!]!;
        const prev = this.moduleStates[m]!.get(key) ?? 0;
        oldP[m] = prev;
        if (!prev) needed += this.moduleEntityBytes(m);
      }
      oldP[4] = this.globalState;
      if (!this.globalState) needed += this.moduleEntityBytes(4);
      if (this.totalStateBytes + needed > this.maxStateBytes)
        throw Error("RWKV_STATE_CAPACITY");

      const mark = this.exports.heap_used();
      const added: Array<[number, string, number]> = [];
      let newGlobal = 0;
      try {
        for (let m = 0; m < 4; m++) {
          const key = ids[STREAM_ID_INDEX[m]!]!;
          let next = oldP[m]!;
          if (!next) {
            next = this.allocate(this.moduleEntityBytes(m));
            added.push([m, key, next]);
          }
          newP[m] = next;
        }
        if (!this.globalState) {
          newGlobal = this.allocate(this.moduleEntityBytes(4));
          newP[4] = newGlobal;
        } else newP[4] = this.globalState;
      } catch (error) {
        this.exports.rewind_to(mark);
        throw error;
      }
      this.ensureViews();
      this.featuresView.set(features, 0);
      this.oldView.set(oldP.subarray(0, 5), 0);
      this.newView.set(newP.subarray(0, 5), 0);
      const p = this.exports.run(
        this.featurePointer,
        this.oldPointer,
        this.newPointer,
        1,
        this.compactMask,
      );
      for (const [m, key, ptr] of added) {
        this.moduleStates[m]!.set(key, ptr);
        this.totalStateBytes += this.moduleEntityBytes(m);
      }
      if (newGlobal) {
        this.globalState = newGlobal;
        this.totalStateBytes += this.moduleEntityBytes(4);
      }
      return p;
    }

    for (let m = 0; m < 4; m++)
      oldP[m] = this.moduleStates[m]!.get(ids[STREAM_ID_INDEX[m]!]!) ?? 0;
    oldP[4] = this.globalState;
    this.ensureViews();
    this.featuresView.set(features, 0);
    this.oldView.set(oldP.subarray(0, 5), 0);
    return this.exports.run(
      this.featurePointer,
      this.oldPointer,
      0,
      0,
      this.compactMask,
    );
  }

  predictBatch(
    features: Float32Array,
    idsList: readonly (readonly string[])[],
  ): number[] {
    const n = idsList.length;
    if (n === 0) return [];
    const results = new Array<number>(n);
    const oldP = this.hostOld;
    const m0 = this.moduleStates[0]!,
      m1 = this.moduleStates[1]!,
      m2 = this.moduleStates[2]!,
      m3 = this.moduleStates[3]!,
      g = this.globalState;
    for (let start = 0; start < n; start += this.maxBatch) {
      const count = Math.min(this.maxBatch, n - start);
      for (let bi = 0; bi < count; bi++) {
        const ids = idsList[start + bi]!;
        const off = bi * 5;
        oldP[off + 0] = m0.get(ids[0]!) ?? 0;
        oldP[off + 1] = m1.get(ids[2]!) ?? 0;
        oldP[off + 2] = m2.get(ids[1]!) ?? 0;
        oldP[off + 3] = m3.get(ids[3]!) ?? 0;
        oldP[off + 4] = g;
      }
      this.ensureViews();
      this.featuresView.set(
        features.subarray(start * 92, (start + count) * 92),
        0,
      );
      this.oldView.set(oldP.subarray(0, count * 5), 0);
      this.exports.predict_batch(
        this.featurePointer,
        this.oldPointer,
        this.outPointer,
        count,
        this.compactMask,
      );
      for (let bi = 0; bi < count; bi++)
        results[start + bi] = this.outView[bi]!;
    }
    return results;
  }

  retainBatch(
    features: Float32Array,
    idsList: readonly (readonly string[])[],
  ): void {
    const n = idsList.length;
    if (n === 0) return;
    this.checkCapacity(idsList);
    const oldP = this.hostOld,
      newP = this.hostNew,
      prevP = this.hostPrev;
    for (let start = 0; start < n; start += this.maxBatch) {
      const count = Math.min(this.maxBatch, n - start);
      const mark = this.exports.heap_used();
      for (let m = 0; m < 4; m++) {
        this.chunkSeen[m]!.clear();
        this.chunkAlloc[m]!.clear();
      }
      let newGlobal = 0;
      try {
        for (let bi = 0; bi < count; bi++) {
          const ids = idsList[start + bi]!;
          const off = bi * 5;
          for (let m = 0; m < 4; m++) {
            const key = ids[STREAM_ID_INDEX[m]!]!;
            const prev = this.chunkSeen[m]!.get(key);
            prevP[off + m] = prev === undefined ? -1 : prev;
            this.chunkSeen[m]!.set(key, bi);
            const existing = this.moduleStates[m]!.get(key) ?? 0;
            oldP[off + m] = existing;
            let dst = existing || (this.chunkAlloc[m]!.get(key) ?? 0);
            if (!dst) {
              dst = this.allocate(this.moduleEntityBytes(m));
              this.chunkAlloc[m]!.set(key, dst);
            }
            newP[off + m] = dst;
          }
          prevP[off + 4] = bi - 1;
          oldP[off + 4] = this.globalState;
          let gDst = this.globalState || newGlobal;
          if (!gDst) {
            newGlobal = this.allocate(this.moduleEntityBytes(4));
            gDst = newGlobal;
          }
          newP[off + 4] = gDst;
        }
      } catch (error) {
        this.exports.rewind_to(mark);
        throw error;
      }
      this.ensureViews();
      this.featuresView.set(
        features.subarray(start * 92, (start + count) * 92),
        0,
      );
      this.oldView.set(oldP.subarray(0, count * 5), 0);
      this.newView.set(newP.subarray(0, count * 5), 0);
      this.prevView.set(prevP.subarray(0, count * 5), 0);
      this.exports.retain_batch(
        this.featurePointer,
        this.oldPointer,
        this.newPointer,
        this.prevPointer,
        count,
        this.compactMask,
      );
      for (let m = 0; m < 4; m++) {
        const bytes = this.moduleEntityBytes(m);
        for (const [key, ptr] of this.chunkAlloc[m]!) {
          this.moduleStates[m]!.set(key, ptr);
          this.totalStateBytes += bytes;
        }
      }
      if (newGlobal) {
        this.globalState = newGlobal;
        this.totalStateBytes += this.moduleEntityBytes(4);
      }
    }
  }

  reset() {
    this.exports.rewind_to(this.stateStart);
    for (const map of this.moduleStates) map.clear();
    this.globalState = 0;
    this.totalStateBytes = 0;
    this.refresh();
  }

  /** Per-module entity key lists (5 modules: card, deck, note, preset, global). */
  bindings(): string[][] {
    return [
      [...this.moduleStates[0]!.keys()],
      [...this.moduleStates[1]!.keys()],
      [...this.moduleStates[2]!.keys()],
      [...this.moduleStates[3]!.keys()],
      this.globalState ? ["global"] : [],
    ];
  }

  restoreBindings(bindings: string[][]) {
    if (
      bindings.length !== 5 ||
      bindings.some(
        (keys) =>
          !Array.isArray(keys) ||
          new Set(keys).size !== keys.length ||
          keys.some((k) => typeof k !== "string" || k.length > 100),
      ) ||
      bindings[4]!.length > 1 ||
      (bindings[4]!.length === 1 && bindings[4]![0] !== "global")
    )
      throw Error("Invalid neural bindings");
    let needed = 0;
    for (let m = 0; m < 5; m++)
      needed += bindings[m]!.length * this.moduleEntityBytes(m);
    if (needed > this.maxStateBytes) throw Error("RWKV_STATE_CAPACITY");
    this.reset();
    let ptr = needed ? this.allocate(needed) : 0;
    for (let m = 0; m < 4; m++) {
      const bytes = this.moduleEntityBytes(m);
      for (const key of bindings[m]!) {
        this.moduleStates[m]!.set(key, ptr);
        ptr += bytes;
        this.totalStateBytes += bytes;
      }
    }
    if (bindings[4]!.length === 1) {
      const bytes = this.moduleEntityBytes(4);
      this.globalState = ptr;
      ptr += bytes;
      this.totalStateBytes += bytes;
    }
    this.refresh();
  }

  *snapshotChunks() {
    for (let m = 0; m < 4; m++) {
      const bytes = this.moduleEntityBytes(m);
      for (const ptr of this.moduleStates[m]!.values())
        yield new Uint8Array(this.exports.memory.buffer, ptr, bytes).slice();
    }
    if (this.globalState) {
      const bytes = this.moduleEntityBytes(4);
      yield new Uint8Array(
        this.exports.memory.buffer,
        this.globalState,
        bytes,
      ).slice();
    }
  }

  private statePointer(moduleIndex: number, key: string): number | undefined {
    return moduleIndex === 4
      ? key === "global"
        ? this.globalState || undefined
        : undefined
      : this.moduleStates[moduleIndex]?.get(key);
  }

  stateSlice(moduleIndex: number, key: string): Uint8Array {
    const pointer = this.statePointer(moduleIndex, key);
    if (!pointer) throw Error("Invalid neural checkpoint size");
    return new Uint8Array(
      this.exports.memory.buffer,
      pointer,
      this.moduleEntityBytes(moduleIndex),
    );
  }

  validateState(moduleIndex: number, key: string): void {
    const pointer = this.statePointer(moduleIndex, key);
    if (!pointer) throw Error("Invalid neural checkpoint size");
    const buf = this.exports.memory.buffer;
    const isCompact = (this.compactMask & (1 << moduleIndex)) !== 0;
    const stride = this.moduleBlockBytes(moduleIndex);
    const blocks = MODULE_BLOCKS[moduleIndex]!;
    for (let b = 0; b < blocks; b++) {
      const base = pointer + b * stride;
      if (isCompact) {
        // Validate time[128] + scales[128] (first 256 floats) and channel[128] (at +9216).
        const head = new Float32Array(buf, base, 256);
        for (let i = 0; i < 128; i++)
          if (!Number.isFinite(head[i]!))
            throw Error("Invalid neural checkpoint values");
        for (let i = 128; i < 256; i++)
          if (!Number.isFinite(head[i]!) || head[i]! < 0)
            throw Error("Invalid neural checkpoint values");
        const ch = new Float32Array(buf, base + 9216, 128);
        for (let i = 0; i < 128; i++)
          if (!Number.isFinite(ch[i]!))
            throw Error("Invalid neural checkpoint values");
      } else {
        const all = new Float32Array(buf, base, 4352);
        for (let i = 0; i < 4352; i++)
          if (!Number.isFinite(all[i]!))
            throw Error("Invalid neural checkpoint values");
      }
    }
  }

  restoreState(moduleIndex: number, key: string, bytes: Uint8Array) {
    const expected = this.moduleEntityBytes(moduleIndex);
    if (bytes.byteLength !== expected)
      throw Error("Invalid neural checkpoint size");
    this.stateSlice(moduleIndex, key).set(bytes);
    this.validateState(moduleIndex, key);
  }

  stateBytes() {
    return this.totalStateBytes;
  }

  heapBytes() {
    return this.exports.heap_used();
  }
}
