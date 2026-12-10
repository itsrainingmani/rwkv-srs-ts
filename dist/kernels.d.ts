export interface LinearBackend {
    matvec(w: Float32Array, x: Float32Array, rows: number, cols: number, bias: Float32Array | undefined, out: Float32Array): Float32Array;
}
/** Dense F32 matrix-vector experiments. Weight packing is cached per immutable tensor. */
export type Kernel = "scalar" | "unroll4" | "rows4" | "packed4" | "packed8" | "rows8" | "packed16";
export declare function matvec(w: Float32Array, x: Float32Array, rows: number, cols: number, bias: Float32Array | undefined, kernel: Kernel, out?: Float32Array): Float32Array<ArrayBufferLike>;
