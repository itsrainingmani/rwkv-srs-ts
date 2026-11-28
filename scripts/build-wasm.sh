#!/bin/sh
set -eu

export ZIG_GLOBAL_CACHE_DIR="${TMPDIR:-/tmp}/rwkv-srs-ts-zig-global"
export ZIG_LOCAL_CACHE_DIR="${TMPDIR:-/tmp}/rwkv-srs-ts-zig-local"

COMMON="-target wasm32-wasi -msimd128 -O3 -DRWKV_FAST_EXP -mexec-model=reactor -Wl,--export-memory -Wl,--export=__heap_base -Wl,--strip-all -Wl,-z,stack-size=262144"

# 1. Portable standard WebAssembly SIMD128 (packed-16 GEMM)
zig cc $COMMON -DRWKV_KERNEL=3 -o wasm/model-simd.wasm wasm/model.c

# 2. Relaxed-SIMD FMA (packed-16 GEMM + f32x4.relaxed_madd; V8 / Node / Cloudflare Workers)
zig cc $COMMON -mrelaxed-simd -DRWKV_KERNEL=3 -DRWKV_FMA -o wasm/model-fma.wasm wasm/model.c

# 3. Standard SIMD128 row-major alternative (unpacked weights)
zig cc $COMMON -o wasm/model-rows.wasm wasm/model.c

chmod 644 wasm/model-simd.wasm wasm/model-fma.wasm wasm/model-rows.wasm
