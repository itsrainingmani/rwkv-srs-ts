# WebAssembly Artifacts & Third-Party Notices

The SIMD kernels and static RWKV-P V1 execution plan in `wasm/kernels.c` and
`wasm/model.c` were written from scratch for this TypeScript/WebAssembly port.
The model equations and feature schema follow the upstream RWKV-P V1 spaced
repetition model (`open-spaced-repetition/srs-benchmark` and `zaguk/rwkv-srs`).
External model weights (`model.safetensors`, fetched separately via
`npm run fetch-model` and never committed to this repository) retain their
upstream license and terms.

## Checked-in WebAssembly Modules

All modules are compiled with `zig cc` (`wasm32-wasi`, `-mexec-model=reactor`,
`-O3`, 256 KiB stack, no `-ffast-math`, F32 weights) and bundle WASI libc/musl
math routines whose license notices are retained in `wasm/licenses/`.

| Artifact | Compiler Flags | Runtime Requirement |
|---|---|---|
| `wasm/model-simd.wasm` | `-msimd128 -DRWKV_KERNEL=3 -DRWKV_FAST_EXP` | Standard WebAssembly SIMD128 (V8, Node, Cloudflare Workers, SpiderMonkey, JavaScriptCore/Safari) |
| `wasm/model-fma.wasm` | `-msimd128 -mrelaxed-simd -DRWKV_KERNEL=3 -DRWKV_FAST_EXP -DRWKV_FMA` | WebAssembly Relaxed SIMD (`f32x4.relaxed_madd`; V8 / Chrome 114+ / Node 22+ or Node 20 with `--experimental-relaxed-simd` / Cloudflare Workers) |
| `wasm/model-rows.wasm` | `-msimd128 -DRWKV_FAST_EXP` | Standard WebAssembly SIMD128, row-major weights (no packing) |

The only host import is `wasi_snapshot_preview1.random_get`, called once during
libc startup and satisfied by Web Crypto (`crypto.getRandomValues`). Neural
inference itself performs zero host callbacks, I/O, or dynamic allocations on the
JS heap. The identity-encoding PRNG (`MT19937`, seed `5489`) stays in
deterministic TypeScript (`src/features.ts`) and is completely independent of
WASI entropy.

Rebuild all three artifacts from the repository root with:

```sh
npm run build:wasm
```
