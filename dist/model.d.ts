/** Experimental personal-use RWKV-P V1 inference, no native or framework dependency.
 * Equations: open-spaced-repetition/srs-benchmark/rwkv/model/{srs_model_rnn,rwkv_rnn_model,rwkv_ops}.py.
 * External weights and reference implementation retain their upstream terms.
 */
import { matvec, type Kernel, type LinearBackend } from "./kernels.js";
export type Tensor = {
    shape: number[];
    data: Float32Array;
};
export type Weights = Map<string, Tensor>;
export { matvec };
export type { Kernel };
export type StateStorage = "f32" | "compact";
export interface NeuralBackend {
    run(features: Float32Array, ids: readonly string[], commit?: boolean): number;
    predictBatch?(features: Float32Array, idsList: readonly (readonly string[])[]): number[];
    retainBatch?(features: Float32Array, idsList: readonly (readonly string[])[]): void;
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
export declare function loadWeights(buffer: ArrayBuffer): Weights;
type State = {
    time: Float32Array;
    matrix: Float32Array;
    channel: Float32Array;
};
type Block = {
    t: string;
    c: string;
    state: Map<string, State>;
};
export declare class NeuralModel {
    readonly weights: Weights;
    readonly blocks: Block[][];
    readonly kernel: Kernel;
    readonly algebra: boolean;
    readonly scratch: boolean;
    readonly linearBackend: LinearBackend | undefined;
    private queryArena;
    private answerArena;
    private arena;
    constructor(weights: Weights, options?: ModelOptions);
    alloc(n: number): Float32Array<ArrayBufferLike>;
    weight(name: string): Float32Array<ArrayBufferLike>;
    linear(name: string, x: Float32Array): Float32Array<ArrayBufferLike>;
    normalize(name: string, x: Float32Array, groups?: number, eps?: number): Float32Array<ArrayBufferLike>;
    lora(name: string, x: Float32Array, nonlinear?: boolean): Float32Array<ArrayBufferLike>;
    run(features: Float32Array, ids: readonly string[], commit?: boolean): number;
    reset(): void;
    stateBytes(): number;
}
