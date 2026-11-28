/** Experimental personal-use RWKV-P V1 inference, no native or framework dependency.
 * Equations: open-spaced-repetition/srs-benchmark/rwkv/model/{srs_model_rnn,rwkv_rnn_model,rwkv_ops}.py.
 * External weights and reference implementation retain their upstream terms.
 */
import { matvec, type Kernel, type LinearBackend } from "./kernels.js";
export type Tensor = { shape: number[]; data: Float32Array };
export type Weights = Map<string, Tensor>;
export { matvec };
export type { Kernel };
export type StateStorage = "f32" | "compact";
export interface NeuralBackend {
  run(features: Float32Array, ids: readonly string[], commit?: boolean): number;
  predictBatch?(
    features: Float32Array,
    idsList: readonly (readonly string[])[],
  ): number[];
  retainBatch?(
    features: Float32Array,
    idsList: readonly (readonly string[])[],
  ): void;
  checkCapacity?(idsList: readonly (readonly string[])[]): void;
  stateBytes(): number;
  reset(): void;
}
export type ModelOptions = {
  wasm?: WebAssembly.Module;
  stateStorage?: StateStorage;
  neuralBackend?: NeuralBackend;
  kernel?: Kernel;
  algebra?: boolean;
  scratch?: boolean;
  linearBackend?: LinearBackend;
};
export function loadWeights(buffer: ArrayBuffer): Weights {
  const view = new DataView(buffer);
  const length = Number(view.getBigUint64(0, true));
  const header = JSON.parse(
    new TextDecoder().decode(new Uint8Array(buffer, 8, length)),
  );
  const weights: Weights = new Map();
  for (const [name, value] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const v = value as {
      dtype: string;
      shape: number[];
      data_offsets: number[];
    };
    if (v.dtype !== "F32") throw Error("Only F32 safetensors supported");
    weights.set(name, {
      shape: v.shape,
      data: new Float32Array(
        buffer,
        8 + length + v.data_offsets[0]!,
        (v.data_offsets[1]! - v.data_offsets[0]!) / 4,
      ),
    });
  }
  return weights;
}
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
function activate(
  x: Float32Array,
  kind: "silu" | "sigmoid" | "tanh" | "relu2" | "relu",
) {
  for (let i = 0; i < x.length; i++) {
    const v = x[i]!;
    x[i] =
      kind === "silu"
        ? v * sigmoid(v)
        : kind === "sigmoid"
          ? sigmoid(v)
          : kind === "tanh"
            ? Math.tanh(v)
            : kind === "relu2"
              ? Math.max(0, v) ** 2
              : Math.max(0, v);
  }
  return x;
}
function norm(
  x: Float32Array,
  w: Float32Array,
  b: Float32Array,
  groups = 1,
  eps = 1e-5,
  out: Float32Array = new Float32Array(x.length),
) {
  const n = x.length / groups;
  for (let start = 0; start < x.length; start += n) {
    let mean = 0;
    for (let i = start; i < start + n; i++) mean += x[i]!;
    mean /= n;
    let variance = 0;
    for (let i = start; i < start + n; i++) variance += (x[i]! - mean) ** 2;
    const inv = 1 / Math.sqrt(variance / n + eps);
    for (let i = start; i < start + n; i++)
      out[i] = (x[i]! - mean) * inv * w[i]! + b[i]!;
  }
  return out;
}
const add = (
  x: Float32Array,
  y: Float32Array,
  z: Float32Array = new Float32Array(x.length),
) => {
  for (let i = 0; i < x.length; i++) z[i] = x[i]! + y[i]!;
  return z;
};
const mix = (
  x: Float32Array,
  y: Float32Array,
  f: Float32Array,
  z: Float32Array = new Float32Array(x.length),
) => {
  for (let i = 0; i < x.length; i++) z[i] = x[i]! + (y[i]! - x[i]!) * f[i]!;
  return z;
};
type State = {
  time: Float32Array;
  matrix: Float32Array;
  channel: Float32Array;
};
type Block = { t: string; c: string; state: Map<string, State> };
class Arena {
  slots: Float32Array[] = [];
  index = 0;
  get(n: number) {
    const i = this.index++;
    let slot = this.slots[i];
    if (!slot || slot.length !== n) {
      slot = new Float32Array(n);
      this.slots[i] = slot;
    }
    return slot;
  }
}
export class NeuralModel {
  readonly weights: Weights;
  readonly blocks: Block[][];
  readonly kernel: Kernel;
  readonly algebra: boolean;
  readonly scratch: boolean;
  readonly linearBackend: LinearBackend | undefined;
  private queryArena = new Arena();
  private answerArena = new Arena();
  private arena: Arena | undefined;
  constructor(weights: Weights, options: ModelOptions = {}) {
    this.weights = weights;
    this.linearBackend = options.linearBackend;
    this.kernel = options.kernel ?? "packed8";
    this.algebra = options.algebra ?? true;
    this.scratch = options.scratch ?? true;
    this.blocks = [3, 4, 2, 3, 4].map((n, m) =>
      Array.from({ length: n }, (_, b) => ({
        t: `rwkv_modules.${m}.blocks.${b}.time_mixer`,
        c: `rwkv_modules.${m}.blocks.${b}.channel_mixer`,
        state: new Map(),
      })),
    );
  }
  alloc(n: number) {
    return this.arena?.get(n) ?? new Float32Array(n);
  }
  weight(name: string) {
    const value = this.weights.get(name);
    if (!value) throw Error("Missing model tensor " + name);
    return value.data;
  }
  linear(name: string, x: Float32Array) {
    const w = this.weights.get(name + ".weight");
    if (!w) throw Error("Missing matrix " + name);
    if (this.linearBackend)
      return this.linearBackend.matvec(
        w.data,
        x,
        w.shape[0]!,
        w.shape[1]!,
        this.weights.get(name + ".bias")?.data,
        this.alloc(w.shape[0]!),
      );
    return matvec(
      w.data,
      x,
      w.shape[0]!,
      w.shape[1]!,
      this.weights.get(name + ".bias")?.data,
      this.kernel,
      this.alloc(w.shape[0]!),
    );
  }
  normalize(name: string, x: Float32Array, groups = 1, eps = 1e-5) {
    return norm(
      x,
      this.weight(name + ".weight"),
      this.weight(name + ".bias"),
      groups,
      eps,
      this.alloc(x.length),
    );
  }
  lora(name: string, x: Float32Array, nonlinear = false) {
    const y = this.linear(name + ".A", x);
    return this.linear(
      name + ".B_and_lamb",
      nonlinear ? activate(y, "tanh") : y,
    );
  }
  run(features: Float32Array, ids: readonly string[], commit = false): number {
    this.arena = this.scratch
      ? commit
        ? this.answerArena
        : this.queryArena
      : undefined;
    if (this.arena) this.arena.index = 0;
    let x = activate(this.linear("features2card.0", features), "silu");
    x = this.normalize("features2card.2", x);
    x = activate(this.linear("features2card.3", x), "silu");
    // Module execution order differs from identity feature order: card, deck, note, preset, global.
    const streamIds = [ids[0]!, ids[2]!, ids[1]!, ids[3]!, "global"];
    for (let m = 0; m < 5; m++) {
      let v0: Float32Array | undefined;
      for (const block of this.blocks[m]!) {
        const { t, c } = block;
        const old = block.state.get(streamIds[m]!);
        const normalized = this.normalize(t + ".layer_norm", x);
        const shifted = old?.time ?? normalized;
        const lerp = this.weight(t + ".rkvdag_lerp");
        const inputs = Array.from({ length: 8 }, (_, i) =>
          mix(
            normalized,
            shifted,
            lerp.subarray(i * 128, (i + 1) * 128),
            this.alloc(128),
          ),
        );
        const r = this.linear(t + ".W_r", inputs[0]!);
        let k = this.linear(t + ".W_k", inputs[1]!);
        let v = this.linear(t + ".W_v", inputs[2]!);
        const ks = activate(
          this.linear(t + ".k_scale_linear", inputs[6]!),
          "sigmoid",
        );
        const vs = activate(
          this.linear(t + ".v_scale_linear", inputs[7]!),
          "sigmoid",
        );
        // Keep the raw first-layer value: the current value is normalized in-place below.
        if (v0)
          v = mix(
            v,
            v0,
            activate(this.lora(t + ".v_lora_simple", inputs[2]!), "sigmoid"),
            this.alloc(128),
          );
        else {
          v0 = this.alloc(128);
          v0.set(v);
        }
        const a = activate(
          this.lora(t + ".a_lora_simple", inputs[4]!),
          "sigmoid",
        );
        const g = this.linear(
          t + ".lora_B_g",
          activate(this.linear(t + ".lora_A_g", inputs[5]!), "sigmoid"),
        );
        const decay = this.lora(t + ".d_lora_mlp", inputs[3]!, true);
        const w = this.alloc(128);
        for (let j = 0; j < 128; j++)
          w[j] = Math.exp(-0.6065306597126334 * sigmoid(decay[j]!));
        const kd = this.alloc(128);
        for (let head = 0; head < 4; head++) {
          let kn = 0,
            vn = 0;
          const start = head * 32;
          for (let j = start; j < start + 32; j++) {
            kn += k[j]! ** 2;
            vn += v[j]! ** 2;
          }
          kn = Math.max(Math.sqrt(kn), 1e-12);
          vn = Math.max(Math.sqrt(vn), 1e-12);
          for (let j = start; j < start + 32; j++) {
            kd[j] = (ks[head]! * k[j]!) / kn;
            k[j] = kd[j]! * a[j]!;
            v[j] = (vs[head]! * v[j]!) / vn;
          }
        }
        // Queries only need S'r, so distribute the readout across the state update.
        // Answers materialize and retain the full matrix for subsequent events.
        const matrix = commit || !this.algebra ? this.alloc(4096) : null;
        const out = this.alloc(128);
        const previous = old?.matrix;
        for (let head = 0; head < 4; head++) {
          const start = head * 32;
          let dotkr = 0,
            dotakr = 0;
          if (!matrix)
            for (let j = start; j < start + 32; j++) {
              dotkr += k[j]! * r[j]!;
              dotakr += a[j]! * kd[j]! * r[j]!;
            }
          for (let i = 0; i < 32; i++) {
            const offset = head * 1024 + i * 32;
            let dot = 0;
            if (previous)
              for (let j = 0; j < 32; j++)
                dot += previous[offset + j]! * kd[start + j]!;
            let y = 0;
            if (matrix) {
              for (let j = 0; j < 32; j++) {
                const idx = start + j;
                const value =
                  (previous?.[offset + j] ?? 0) * w[idx]! -
                  dot * a[idx]! * kd[idx]! +
                  v[start + i]! * k[idx]!;
                matrix[offset + j] = value;
                y += matrix[offset + j]! * r[idx]!;
              }
            } else {
              if (previous)
                for (let j = 0; j < 32; j++)
                  y += previous[offset + j]! * w[start + j]! * r[start + j]!;
              y += v[start + i]! * dotkr - dot * dotakr;
            }
            out[start + i] = y;
          }
        }
        let y = this.normalize(t + ".out_group_norm", out, 4, 64e-5);
        const bonus = this.weight(t + ".bonus");
        for (let head = 0; head < 4; head++) {
          let dot = 0;
          for (let j = head * 32; j < (head + 1) * 32; j++)
            dot += r[j]! * bonus[j]! * k[j]!;
          for (let j = head * 32; j < (head + 1) * 32; j++)
            y[j] = g[j]! * (y[j]! + dot * v[j]!);
        }
        x = add(x, this.linear(t + ".W_o", y), this.alloc(128));
        const channel = this.normalize(c + ".layer_norm", x);
        const hidden = activate(
          this.linear(
            c + ".W_k",
            mix(
              channel,
              old?.channel ?? channel,
              this.weight(c + ".lerp_k"),
              this.alloc(128),
            ),
          ),
          "relu2",
        );
        x = add(x, this.linear(c + ".W_v", hidden), this.alloc(128));
        // Scratch arrays are ephemeral; retained state must own its buffers.
        if (commit)
          block.state.set(streamIds[m]!, {
            time: normalized.slice(),
            matrix: matrix!.slice(),
            channel: channel.slice(),
          });
      }
    }
    x = this.normalize("prehead_norm", x);
    const logits = this.linear(
      "p_linear",
      activate(this.linear("head_p.0", x), "relu"),
    );
    let max = -Infinity;
    for (const v of logits) max = Math.max(max, v);
    let sum = 0;
    for (const v of logits) sum += Math.exp(v - max);
    return Math.max(
      1e-5,
      Math.min(1 - 1e-5, 1 - Math.exp(logits[0]! - max) / sum),
    );
  }
  reset() {
    for (const module of this.blocks)
      for (const block of module) block.state.clear();
  }
  stateBytes() {
    let bytes = 0;
    for (const module of this.blocks)
      for (const b of module)
        for (const state of b.state.values())
          bytes +=
            state.matrix.byteLength +
            state.time.byteLength +
            state.channel.byteLength;
    return bytes;
  }
}
