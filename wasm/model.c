/* Personal V1 inference backend. Static model plan; no host callbacks during
 * inference. Supports both F32 and compact per-row INT16 recurrent states,
 * plus layer-by-layer batched GEMM for predictMany and bulk retainMany.
 * Libc initialization uses Web Crypto entropy. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <wasm_simd128.h>

#define EXPORT(name) __attribute__((export_name(name)))
#define ALIGN16 __attribute__((aligned(16)))
#ifndef RWKV_MAX_BATCH
#define RWKV_MAX_BATCH 32
#endif
#define MAX_BATCH RWKV_MAX_BATCH
#define F32_STATE_BYTES 17408u
#define COMPACT_STATE_BYTES 9728u

extern unsigned char __heap_base;
static uint32_t cursor;

EXPORT("allocate") uint32_t allocate(uint32_t bytes) {
  if (!cursor)
    cursor = (uint32_t)(uintptr_t)&__heap_base;
  uint32_t start = (cursor + 15) & ~15u;
  if (bytes > 0x7fffffff - start)
    return 0;
  uint32_t end = start + bytes, pages = __builtin_wasm_memory_size(0);
  if (end > pages * 65536u &&
      __builtin_wasm_memory_grow(0, (end - pages * 65536u + 65535u) / 65536u) ==
          (size_t)-1)
    return 0;
  cursor = end;
  return start;
}
EXPORT("heap_used") uint32_t heap_used(void) { return cursor; }
EXPORT("rewind_to") void rewind_to(uint32_t address) {
  if (address < (uint32_t)(uintptr_t)&__heap_base || address > cursor)
    __builtin_trap();
  cursor = address;
}
EXPORT("max_batch") int max_batch(void) { return MAX_BATCH; }
EXPORT("state_stride") uint32_t state_stride(int compact) {
  return compact ? COMPACT_STATE_BYTES : F32_STATE_BYTES;
}

typedef struct {
  float *w, *b;
  int rows, cols;
} Tensor;
static Tensor tensors[1024];
static int root[6];
enum {
  LN,
  LERP,
  R,
  K,
  V,
  KS,
  VS,
  VA,
  VB,
  AA,
  AB,
  GA,
  GB,
  DA,
  DB,
  GN,
  BONUS,
  O,
  CLN,
  CLERP,
  CK,
  CV,
  FIELDS
};
static int plan[16][FIELDS];

EXPORT("tensor") void tensor(int id, float *w, float *b, int rows, int cols) {
  tensors[id] = (Tensor){w, b, rows, cols};
}
EXPORT("root") void configure_root(int field, int id) { root[field] = id; }
EXPORT("block") void configure_block(int block, int field, int id) {
  plan[block][field] = id;
}

static inline float sum4(v128_t s) {
  v128_t t = wasm_f32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  t = wasm_f32x4_add(t, wasm_i32x4_shuffle(t, t, 1, 0, 3, 2));
  return wasm_f32x4_extract_lane(t, 0);
}

static inline float max4(v128_t s) {
  v128_t t = wasm_f32x4_max(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  t = wasm_f32x4_max(t, wasm_i32x4_shuffle(t, t, 1, 0, 3, 2));
  return wasm_f32x4_extract_lane(t, 0);
}

#ifndef RWKV_KERNEL
#define RWKV_KERNEL 0
#endif
#include "kernels.c"

EXPORT("layout") int layout(void) {
  return RWKV_KERNEL == 2 ? 8 : RWKV_KERNEL == 3 ? 16 : 0;
}

static void linear_batch(int id, const float *X, float *Out, int B,
                         int x_stride, int out_stride) {
  const Tensor *t = tensors + id;
  if (RWKV_KERNEL == 3 && t->rows % 16 == 0)
    gemm_packed16(t->w, t->b, X, Out, t->rows, t->cols, B, x_stride,
                  out_stride);
  else if (RWKV_KERNEL == 2 && t->rows % 8 == 0)
    gemm_packed8(t->w, t->b, X, Out, t->rows, t->cols, B, x_stride, out_stride);
  else
    gemm_rows4(t->w, t->b, X, Out, t->rows, t->cols, B, x_stride, out_stride);
}

static inline void linear(int id, const float *x, float *out) {
  linear_batch(id, x, out, 1, 0, 0);
}

static void norm_vec(int id, const float *x, float *out, int groups,
                     float eps) {
  const Tensor *t = tensors + id;
  int n = t->rows / groups;
  const float *w = t->w, *b = t->b;
  for (int start = 0; start < t->rows; start += n) {
    v128_t ms = wasm_f32x4_splat(0);
    for (int i = start; i < start + n; i += 4)
      ms = wasm_f32x4_add(ms, wasm_v128_load(x + i));
    float mean = sum4(ms) / (float)n;
    v128_t mv = wasm_f32x4_splat(mean), vs = wasm_f32x4_splat(0);
    for (int i = start; i < start + n; i += 4) {
      v128_t d = wasm_f32x4_sub(wasm_v128_load(x + i), mv);
      vs = MADD(d, d, vs);
    }
    v128_t inv = wasm_f32x4_splat(1.0f / sqrtf(sum4(vs) / (float)n + eps));
    for (int i = start; i < start + n; i += 4) {
      v128_t v = wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(x + i), mv), inv);
      wasm_v128_store(
          out + i,
          MADD(v, wasm_v128_load(w + i), wasm_v128_load(b + i)));
    }
  }
}

static inline float sigmoid_scalar(float x) { return 1.0f / (1.0f + expf(-x)); }

#ifdef RWKV_FAST_EXP
/* Range reduction + degree-7 Taylor polynomial on [-ln(2)/2, ln(2)/2].
 * Accurate to ~1 ULP in F32 for all bounded sigmoid/tanh/decay gates. */
static inline v128_t fast_exp4(v128_t x) {
  x = wasm_f32x4_min(wasm_f32x4_max(x, wasm_f32x4_splat(-80.0f)),
                     wasm_f32x4_splat(80.0f));
  v128_t n = wasm_f32x4_nearest(
      wasm_f32x4_mul(x, wasm_f32x4_splat(1.4426950408889634f)));
  v128_t r = wasm_f32x4_sub(
      wasm_f32x4_sub(x,
                     wasm_f32x4_mul(n, wasm_f32x4_splat(0.693145751953125f))),
      wasm_f32x4_mul(n, wasm_f32x4_splat(1.428606765330187e-6f)));
  v128_t y = wasm_f32x4_splat(1.0f / 5040.0f);
  y = MADD(y, r, wasm_f32x4_splat(1.0f / 720.0f));
  y = MADD(y, r, wasm_f32x4_splat(1.0f / 120.0f));
  y = MADD(y, r, wasm_f32x4_splat(1.0f / 24.0f));
  y = MADD(y, r, wasm_f32x4_splat(1.0f / 6.0f));
  y = MADD(y, r, wasm_f32x4_splat(0.5f));
  y = MADD(y, r, wasm_f32x4_splat(1.0f));
  y = MADD(y, r, wasm_f32x4_splat(1.0f));
  v128_t scale = wasm_i32x4_shl(
      wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23);
  return wasm_f32x4_mul(y, scale);
}
static inline v128_t fast_sig4(v128_t x) {
  return wasm_f32x4_div(
      wasm_f32x4_splat(1.0f),
      wasm_f32x4_add(wasm_f32x4_splat(1.0f), fast_exp4(wasm_f32x4_neg(x))));
}
static inline v128_t fast_tanh4(v128_t x) {
  v128_t s = fast_sig4(wasm_f32x4_add(x, x));
  return wasm_f32x4_sub(wasm_f32x4_add(s, s), wasm_f32x4_splat(1.0f));
}
EXPORT("sigmoid_test") float sigmoid_test(float x) {
  return wasm_f32x4_extract_lane(fast_sig4(wasm_f32x4_splat(x)), 0);
}
static void sig_vec(float *x, int n) {
  for (int i = 0; i < n; i += 4)
    wasm_v128_store(x + i, fast_sig4(wasm_v128_load(x + i)));
}
static void silu_vec(float *x, int n) {
  for (int i = 0; i < n; i += 4) {
    v128_t v = wasm_v128_load(x + i);
    wasm_v128_store(x + i, wasm_f32x4_mul(v, fast_sig4(v)));
  }
}
static void tanh_vec(float *x, int n) {
  for (int i = 0; i < n; i += 4)
    wasm_v128_store(x + i, fast_tanh4(wasm_v128_load(x + i)));
}
static void decay_vec(float *x, int n) {
  v128_t c = wasm_f32x4_splat(-0.6065306597126334f);
  for (int i = 0; i < n; i += 4)
    wasm_v128_store(
        x + i, fast_exp4(wasm_f32x4_mul(c, fast_sig4(wasm_v128_load(x + i)))));
}
#else
static void sig_vec(float *x, int n) {
  for (int i = 0; i < n; i++)
    x[i] = sigmoid_scalar(x[i]);
}
static void silu_vec(float *x, int n) {
  for (int i = 0; i < n; i++)
    x[i] *= sigmoid_scalar(x[i]);
}
static void tanh_vec(float *x, int n) {
  for (int i = 0; i < n; i++)
    x[i] = tanhf(x[i]);
}
static void decay_vec(float *x, int n) {
  for (int i = 0; i < n; i++)
    x[i] = expf(-0.6065306597126334f * sigmoid_scalar(x[i]));
}
#endif

static inline void relu_vec(float *x, int n) {
  v128_t z = wasm_f32x4_splat(0.0f);
  for (int i = 0; i < n; i += 4)
    wasm_v128_store(x + i, wasm_f32x4_max(wasm_v128_load(x + i), z));
}

static inline void relu2_vec(float *x, int n) {
  v128_t z = wasm_f32x4_splat(0.0f);
  for (int i = 0; i < n; i += 4) {
    v128_t v = wasm_f32x4_max(wasm_v128_load(x + i), z);
    wasm_v128_store(x + i, wasm_f32x4_mul(v, v));
  }
}

static inline void add_inplace(float *x, const float *y, int n) {
  for (int i = 0; i < n; i += 4)
    wasm_v128_store(x + i,
                    wasm_f32x4_add(wasm_v128_load(x + i), wasm_v128_load(y + i)));
}

static inline void lerp_from_diff(const float *base, const float *diff,
                                  const float *f, float *out) {
  for (int j = 0; j < 128; j += 4)
    wasm_v128_store(
        out + j,
        MADD(wasm_v128_load(diff + j), wasm_v128_load(f + j),
             wasm_v128_load(base + j)));
}

static inline void sub_vec128(const float *a, const float *b, float *out) {
  for (int j = 0; j < 128; j += 4)
    wasm_v128_store(out + j,
                    wasm_f32x4_sub(wasm_v128_load(a + j), wasm_v128_load(b + j)));
}

static void kv_norm_scale(float *k, float *v, float *kd, const float *a,
                          const float *ks, const float *vs) {
  for (int h = 0; h < 4; h++) {
    int start = h * 32;
    v128_t knv = wasm_f32x4_splat(0.0f), vnv = knv;
    for (int j = start; j < start + 32; j += 4) {
      v128_t kv = wasm_v128_load(k + j);
      v128_t vv = wasm_v128_load(v + j);
      knv = MADD(kv, kv, knv);
      vnv = MADD(vv, vv, vnv);
    }
    float kn = fmaxf(sqrtf(sum4(knv)), 1e-12f);
    float vn = fmaxf(sqrtf(sum4(vnv)), 1e-12f);
    v128_t ksc = wasm_f32x4_splat(ks[h] / kn);
    v128_t vsc = wasm_f32x4_splat(vs[h] / vn);
    for (int j = start; j < start + 32; j += 4) {
      v128_t kdv = wasm_f32x4_mul(wasm_v128_load(k + j), ksc);
      wasm_v128_store(kd + j, kdv);
      wasm_v128_store(k + j, wasm_f32x4_mul(kdv, wasm_v128_load(a + j)));
      wasm_v128_store(v + j, wasm_f32x4_mul(wasm_v128_load(v + j), vsc));
    }
  }
}

static void bonus_and_gate(float *y, const float *r, const float *k,
                           const float *v, const float *g, const float *bonus) {
  for (int h = 0; h < 4; h++) {
    int start = h * 32;
    v128_t dv = wasm_f32x4_splat(0.0f);
    for (int j = start; j < start + 32; j += 4)
      dv = MADD(wasm_f32x4_mul(wasm_v128_load(r + j), wasm_v128_load(bonus + j)),
                wasm_v128_load(k + j), dv);
    v128_t ds = wasm_f32x4_splat(sum4(dv));
    for (int j = start; j < start + 32; j += 4) {
      v128_t val = MADD(ds, wasm_v128_load(v + j), wasm_v128_load(y + j));
      wasm_v128_store(y + j, wasm_f32x4_mul(wasm_v128_load(g + j), val));
    }
  }
}

/* ---- WKV Readout & Update (F32 and Compact per-row INT16) ---- */

static void wkv_read_zero(const float *r, const float *k, const float *v,
                          float *out) {
  for (int h = 0; h < 4; h++) {
    int start = h * 32;
    v128_t dk = wasm_f32x4_splat(0.0f);
    for (int j = start; j < start + 32; j += 4)
      dk = MADD(wasm_v128_load(k + j), wasm_v128_load(r + j), dk);
    v128_t dks = wasm_f32x4_splat(sum4(dk));
    for (int j = start; j < start + 32; j += 4)
      wasm_v128_store(out + j, wasm_f32x4_mul(wasm_v128_load(v + j), dks));
  }
}

static void wkv_read_f32(const uint8_t *oldBase, const float *r, const float *k,
                         const float *v, const float *w, const float *a,
                         const float *kd, float *out) {
  if (!oldBase) {
    wkv_read_zero(r, k, v, out);
    return;
  }
  const float *old = (const float *)(oldBase + 512);
  ALIGN16 float wr[32];
  for (int h = 0; h < 4; h++) {
    int start = h * 32;
    v128_t dk = wasm_f32x4_splat(0.0f), dak = dk;
    for (int j = 0; j < 32; j += 4) {
      v128_t rv = wasm_v128_load(r + start + j);
      v128_t kv = wasm_v128_load(k + start + j);
      v128_t kdv = wasm_v128_load(kd + start + j);
      v128_t av = wasm_v128_load(a + start + j);
      wasm_v128_store(wr + j, wasm_f32x4_mul(wasm_v128_load(w + start + j), rv));
      dk = MADD(kv, rv, dk);
      dak = MADD(wasm_f32x4_mul(av, kdv), rv, dak);
    }
    float dotkr = sum4(dk), dotakr = sum4(dak);
    const float *base = old + h * 1024;
    for (int i = 0; i < 32; i += 2) {
      const float *s0 = base + i * 32;
      const float *s1 = s0 + 32;
      v128_t d0 = wasm_f32x4_splat(0.0f), r0 = d0;
      v128_t d1 = d0, r1 = d0;
      for (int j = 0; j < 32; j += 4) {
        v128_t kdv = wasm_v128_load(kd + start + j);
        v128_t wrv = wasm_v128_load(wr + j);
        v128_t m0 = wasm_v128_load(s0 + j);
        v128_t m1 = wasm_v128_load(s1 + j);
        d0 = MADD(m0, kdv, d0);
        r0 = MADD(m0, wrv, r0);
        d1 = MADD(m1, kdv, d1);
        r1 = MADD(m1, wrv, r1);
      }
      out[start + i] = sum4(r0) + v[start + i] * dotkr - sum4(d0) * dotakr;
      out[start + i + 1] =
          sum4(r1) + v[start + i + 1] * dotkr - sum4(d1) * dotakr;
    }
  }
}

static void wkv_read_i16(const uint8_t *oldBase, const float *r, const float *k,
                         const float *v, const float *w, const float *a,
                         const float *kd, float *out) {
  if (!oldBase) {
    wkv_read_zero(r, k, v, out);
    return;
  }
  const float *scales = (const float *)(oldBase + 512);
  const int16_t *mat = (const int16_t *)(oldBase + 1024);
  ALIGN16 float wr[32];
  for (int h = 0; h < 4; h++) {
    int start = h * 32;
    v128_t dk = wasm_f32x4_splat(0.0f), dak = dk;
    for (int j = 0; j < 32; j += 4) {
      v128_t rv = wasm_v128_load(r + start + j);
      v128_t kv = wasm_v128_load(k + start + j);
      v128_t kdv = wasm_v128_load(kd + start + j);
      v128_t av = wasm_v128_load(a + start + j);
      wasm_v128_store(wr + j, wasm_f32x4_mul(wasm_v128_load(w + start + j), rv));
      dk = MADD(kv, rv, dk);
      dak = MADD(wasm_f32x4_mul(av, kdv), rv, dak);
    }
    float dotkr = sum4(dk), dotakr = sum4(dak);
    const int16_t *base = mat + h * 1024;
    for (int i = 0; i < 32; i += 2) {
      float sc0 = scales[start + i], sc1 = scales[start + i + 1];
      if (sc0 != 0.0f && sc1 != 0.0f) {
        const int16_t *r0 = base + i * 32;
        const int16_t *r1 = r0 + 32;
        v128_t d0 = wasm_f32x4_splat(0.0f), rd0 = d0;
        v128_t d1 = d0, rd1 = d0;
        for (int j = 0; j < 32; j += 8) {
          v128_t kd0 = wasm_v128_load(kd + start + j);
          v128_t kd1 = wasm_v128_load(kd + start + j + 4);
          v128_t wr0 = wasm_v128_load(wr + j);
          v128_t wr1 = wasm_v128_load(wr + j + 4);
          v128_t q0 = wasm_v128_load(r0 + j);
          v128_t a0 =
              wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q0));
          v128_t a1 =
              wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q0));
          d0 = MADD(a0, kd0, MADD(a1, kd1, d0));
          rd0 = MADD(a0, wr0, MADD(a1, wr1, rd0));
          v128_t q1 = wasm_v128_load(r1 + j);
          v128_t b0 =
              wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q1));
          v128_t b1 =
              wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q1));
          d1 = MADD(b0, kd0, MADD(b1, kd1, d1));
          rd1 = MADD(b0, wr0, MADD(b1, wr1, rd1));
        }
        out[start + i] =
            (sum4(rd0) - sum4(d0) * dotakr) * sc0 + v[start + i] * dotkr;
        out[start + i + 1] = (sum4(rd1) - sum4(d1) * dotakr) * sc1 +
                             v[start + i + 1] * dotkr;
      } else {
        for (int u = 0; u < 2; u++) {
          float sc = u == 0 ? sc0 : sc1;
          if (sc == 0.0f) {
            out[start + i + u] = v[start + i + u] * dotkr;
            continue;
          }
          const int16_t *row = base + (i + u) * 32;
          v128_t dot = wasm_f32x4_splat(0.0f), rd = dot;
          for (int j = 0; j < 32; j += 8) {
            v128_t q8 = wasm_v128_load(row + j);
            v128_t s0 =
                wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q8));
            v128_t s1 =
                wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q8));
            dot = MADD(s0, wasm_v128_load(kd + start + j), dot);
            rd = MADD(s0, wasm_v128_load(wr + j), rd);
            dot = MADD(s1, wasm_v128_load(kd + start + j + 4), dot);
            rd = MADD(s1, wasm_v128_load(wr + j + 4), rd);
          }
          out[start + i + u] =
              (sum4(rd) - sum4(dot) * dotakr) * sc + v[start + i + u] * dotkr;
        }
      }
    }
  }
}

/* Single-pass F32 WKV state update: loads each 32-float row once into 8 SIMD
 * registers, computes dot, updates S, stores S, and accumulates y = S * r. */
static void wkv_update_f32(const uint8_t *oldBase, uint8_t *newBase,
                           const float *r, const float *k, const float *v,
                           const float *w, const float *a, const float *kd,
                           float *out) {
  const float *old = oldBase ? (const float *)(oldBase + 512) : 0;
  float *dst = (float *)(newBase + 512);
  ALIGN16 float akd[32];
  for (int h = 0; h < 4; h++) {
    int start = h * 32;
    v128_t w0 = wasm_v128_load(w + start + 0),
           w1 = wasm_v128_load(w + start + 4),
           w2 = wasm_v128_load(w + start + 8),
           w3 = wasm_v128_load(w + start + 12),
           w4 = wasm_v128_load(w + start + 16),
           w5 = wasm_v128_load(w + start + 20),
           w6 = wasm_v128_load(w + start + 24),
           w7 = wasm_v128_load(w + start + 28);
    for (int j = 0; j < 32; j += 4)
      wasm_v128_store(
          akd + j,
          wasm_f32x4_mul(wasm_v128_load(a + start + j),
                         wasm_v128_load(kd + start + j)));
    for (int i = 0; i < 32; i++) {
      int offset = h * 1024 + i * 32;
      v128_t s0, s1, s2, s3, s4, s5, s6, s7;
      float d = 0.0f;
      if (old) {
        const float *sp = old + offset;
        s0 = wasm_v128_load(sp + 0);
        s1 = wasm_v128_load(sp + 4);
        s2 = wasm_v128_load(sp + 8);
        s3 = wasm_v128_load(sp + 12);
        s4 = wasm_v128_load(sp + 16);
        s5 = wasm_v128_load(sp + 20);
        s6 = wasm_v128_load(sp + 24);
        s7 = wasm_v128_load(sp + 28);
        v128_t dot = wasm_f32x4_mul(s0, wasm_v128_load(kd + start + 0));
        dot = MADD(s1, wasm_v128_load(kd + start + 4), dot);
        dot = MADD(s2, wasm_v128_load(kd + start + 8), dot);
        dot = MADD(s3, wasm_v128_load(kd + start + 12), dot);
        dot = MADD(s4, wasm_v128_load(kd + start + 16), dot);
        dot = MADD(s5, wasm_v128_load(kd + start + 20), dot);
        dot = MADD(s6, wasm_v128_load(kd + start + 24), dot);
        dot = MADD(s7, wasm_v128_load(kd + start + 28), dot);
        d = sum4(dot);
      } else {
        s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = wasm_f32x4_splat(0.0f);
      }
      v128_t ndv = wasm_f32x4_splat(-d), vv = wasm_f32x4_splat(v[start + i]);
      s0 = MADD(vv, wasm_v128_load(k + start + 0),
                MADD(ndv, wasm_v128_load(akd + 0), wasm_f32x4_mul(s0, w0)));
      s1 = MADD(vv, wasm_v128_load(k + start + 4),
                MADD(ndv, wasm_v128_load(akd + 4), wasm_f32x4_mul(s1, w1)));
      s2 = MADD(vv, wasm_v128_load(k + start + 8),
                MADD(ndv, wasm_v128_load(akd + 8), wasm_f32x4_mul(s2, w2)));
      s3 = MADD(vv, wasm_v128_load(k + start + 12),
                MADD(ndv, wasm_v128_load(akd + 12), wasm_f32x4_mul(s3, w3)));
      s4 = MADD(vv, wasm_v128_load(k + start + 16),
                MADD(ndv, wasm_v128_load(akd + 16), wasm_f32x4_mul(s4, w4)));
      s5 = MADD(vv, wasm_v128_load(k + start + 20),
                MADD(ndv, wasm_v128_load(akd + 20), wasm_f32x4_mul(s5, w5)));
      s6 = MADD(vv, wasm_v128_load(k + start + 24),
                MADD(ndv, wasm_v128_load(akd + 24), wasm_f32x4_mul(s6, w6)));
      s7 = MADD(vv, wasm_v128_load(k + start + 28),
                MADD(ndv, wasm_v128_load(akd + 28), wasm_f32x4_mul(s7, w7)));
      float *dp = dst + offset;
      wasm_v128_store(dp + 0, s0);
      wasm_v128_store(dp + 4, s1);
      wasm_v128_store(dp + 8, s2);
      wasm_v128_store(dp + 12, s3);
      wasm_v128_store(dp + 16, s4);
      wasm_v128_store(dp + 20, s5);
      wasm_v128_store(dp + 24, s6);
      wasm_v128_store(dp + 28, s7);
      v128_t yv = wasm_f32x4_mul(s0, wasm_v128_load(r + start + 0));
      yv = MADD(s1, wasm_v128_load(r + start + 4), yv);
      yv = MADD(s2, wasm_v128_load(r + start + 8), yv);
      yv = MADD(s3, wasm_v128_load(r + start + 12), yv);
      yv = MADD(s4, wasm_v128_load(r + start + 16), yv);
      yv = MADD(s5, wasm_v128_load(r + start + 20), yv);
      yv = MADD(s6, wasm_v128_load(r + start + 24), yv);
      yv = MADD(s7, wasm_v128_load(r + start + 28), yv);
      out[start + i] = sum4(yv);
    }
  }
}

/* Single-pass compact per-row INT16 WKV update. */
static void wkv_update_i16(const uint8_t *oldBase, uint8_t *newBase,
                           const float *r, const float *k, const float *v,
                           const float *w, const float *a, const float *kd,
                           float *out) {
  const float *oldScales = oldBase ? (const float *)(oldBase + 512) : 0;
  const int16_t *oldMat = oldBase ? (const int16_t *)(oldBase + 1024) : 0;
  float *newScales = (float *)(newBase + 512);
  int16_t *newMat = (int16_t *)(newBase + 1024);
  ALIGN16 float akd[32];
  for (int h = 0; h < 4; h++) {
    int start = h * 32;
    v128_t w0 = wasm_v128_load(w + start + 0),
           w1 = wasm_v128_load(w + start + 4),
           w2 = wasm_v128_load(w + start + 8),
           w3 = wasm_v128_load(w + start + 12),
           w4 = wasm_v128_load(w + start + 16),
           w5 = wasm_v128_load(w + start + 20),
           w6 = wasm_v128_load(w + start + 24),
           w7 = wasm_v128_load(w + start + 28);
    for (int j = 0; j < 32; j += 4)
      wasm_v128_store(
          akd + j,
          wasm_f32x4_mul(wasm_v128_load(a + start + j),
                         wasm_v128_load(kd + start + j)));
    for (int i = 0; i < 32; i++) {
      int offset = h * 1024 + i * 32;
      v128_t s0, s1, s2, s3, s4, s5, s6, s7;
      float d = 0.0f;
      if (oldMat && oldScales[start + i] != 0.0f) {
        v128_t scv = wasm_f32x4_splat(oldScales[start + i]);
        const int16_t *sp = oldMat + offset;
        v128_t q0 = wasm_v128_load(sp + 0);
        v128_t q1 = wasm_v128_load(sp + 8);
        v128_t q2 = wasm_v128_load(sp + 16);
        v128_t q3 = wasm_v128_load(sp + 24);
        s0 = wasm_f32x4_mul(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q0)), scv);
        s1 = wasm_f32x4_mul(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q0)), scv);
        s2 = wasm_f32x4_mul(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q1)), scv);
        s3 = wasm_f32x4_mul(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q1)), scv);
        s4 = wasm_f32x4_mul(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q2)), scv);
        s5 = wasm_f32x4_mul(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q2)), scv);
        s6 = wasm_f32x4_mul(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q3)), scv);
        s7 = wasm_f32x4_mul(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q3)), scv);
        v128_t dot = wasm_f32x4_mul(s0, wasm_v128_load(kd + start + 0));
        dot = MADD(s1, wasm_v128_load(kd + start + 4), dot);
        dot = MADD(s2, wasm_v128_load(kd + start + 8), dot);
        dot = MADD(s3, wasm_v128_load(kd + start + 12), dot);
        dot = MADD(s4, wasm_v128_load(kd + start + 16), dot);
        dot = MADD(s5, wasm_v128_load(kd + start + 20), dot);
        dot = MADD(s6, wasm_v128_load(kd + start + 24), dot);
        dot = MADD(s7, wasm_v128_load(kd + start + 28), dot);
        d = sum4(dot);
      } else {
        s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = wasm_f32x4_splat(0.0f);
      }
      v128_t ndv = wasm_f32x4_splat(-d), vv = wasm_f32x4_splat(v[start + i]);
      s0 = MADD(vv, wasm_v128_load(k + start + 0),
                MADD(ndv, wasm_v128_load(akd + 0), wasm_f32x4_mul(s0, w0)));
      s1 = MADD(vv, wasm_v128_load(k + start + 4),
                MADD(ndv, wasm_v128_load(akd + 4), wasm_f32x4_mul(s1, w1)));
      s2 = MADD(vv, wasm_v128_load(k + start + 8),
                MADD(ndv, wasm_v128_load(akd + 8), wasm_f32x4_mul(s2, w2)));
      s3 = MADD(vv, wasm_v128_load(k + start + 12),
                MADD(ndv, wasm_v128_load(akd + 12), wasm_f32x4_mul(s3, w3)));
      s4 = MADD(vv, wasm_v128_load(k + start + 16),
                MADD(ndv, wasm_v128_load(akd + 16), wasm_f32x4_mul(s4, w4)));
      s5 = MADD(vv, wasm_v128_load(k + start + 20),
                MADD(ndv, wasm_v128_load(akd + 20), wasm_f32x4_mul(s5, w5)));
      s6 = MADD(vv, wasm_v128_load(k + start + 24),
                MADD(ndv, wasm_v128_load(akd + 24), wasm_f32x4_mul(s6, w6)));
      s7 = MADD(vv, wasm_v128_load(k + start + 28),
                MADD(ndv, wasm_v128_load(akd + 28), wasm_f32x4_mul(s7, w7)));
      v128_t yv = wasm_f32x4_mul(s0, wasm_v128_load(r + start + 0));
      yv = MADD(s1, wasm_v128_load(r + start + 4), yv);
      yv = MADD(s2, wasm_v128_load(r + start + 8), yv);
      yv = MADD(s3, wasm_v128_load(r + start + 12), yv);
      yv = MADD(s4, wasm_v128_load(r + start + 16), yv);
      yv = MADD(s5, wasm_v128_load(r + start + 20), yv);
      yv = MADD(s6, wasm_v128_load(r + start + 24), yv);
      yv = MADD(s7, wasm_v128_load(r + start + 28), yv);
      out[start + i] = sum4(yv);

      v128_t ma = wasm_f32x4_max(wasm_f32x4_abs(s0), wasm_f32x4_abs(s1));
      ma = wasm_f32x4_max(
          ma, wasm_f32x4_max(wasm_f32x4_abs(s2), wasm_f32x4_abs(s3)));
      ma = wasm_f32x4_max(
          ma, wasm_f32x4_max(wasm_f32x4_abs(s4), wasm_f32x4_abs(s5)));
      ma = wasm_f32x4_max(
          ma, wasm_f32x4_max(wasm_f32x4_abs(s6), wasm_f32x4_abs(s7)));
      float mx = max4(ma);
      int16_t *dp = newMat + offset;
      if (mx > 0.0f) {
        newScales[start + i] = mx * (1.0f / 32767.0f);
        v128_t inv = wasm_f32x4_splat(32767.0f / mx);
        wasm_v128_store(
            dp + 0,
            wasm_i16x8_narrow_i32x4(
                wasm_i32x4_trunc_sat_f32x4(
                    wasm_f32x4_nearest(wasm_f32x4_mul(s0, inv))),
                wasm_i32x4_trunc_sat_f32x4(
                    wasm_f32x4_nearest(wasm_f32x4_mul(s1, inv)))));
        wasm_v128_store(
            dp + 8,
            wasm_i16x8_narrow_i32x4(
                wasm_i32x4_trunc_sat_f32x4(
                    wasm_f32x4_nearest(wasm_f32x4_mul(s2, inv))),
                wasm_i32x4_trunc_sat_f32x4(
                    wasm_f32x4_nearest(wasm_f32x4_mul(s3, inv)))));
        wasm_v128_store(
            dp + 16,
            wasm_i16x8_narrow_i32x4(
                wasm_i32x4_trunc_sat_f32x4(
                    wasm_f32x4_nearest(wasm_f32x4_mul(s4, inv))),
                wasm_i32x4_trunc_sat_f32x4(
                    wasm_f32x4_nearest(wasm_f32x4_mul(s5, inv)))));
        wasm_v128_store(
            dp + 24,
            wasm_i16x8_narrow_i32x4(
                wasm_i32x4_trunc_sat_f32x4(
                    wasm_f32x4_nearest(wasm_f32x4_mul(s6, inv))),
                wasm_i32x4_trunc_sat_f32x4(
                    wasm_f32x4_nearest(wasm_f32x4_mul(s7, inv)))));
      } else {
        newScales[start + i] = 0.0f;
        v128_t z = wasm_i32x4_splat(0);
        wasm_v128_store(dp + 0, z);
        wasm_v128_store(dp + 8, z);
        wasm_v128_store(dp + 16, z);
        wasm_v128_store(dp + 24, z);
      }
    }
  }
}

/* ---- Single-item forward pass (used for predict(row) / retain(row)) ---- */

static void lora_single(int A, int B, const float *x, float *out, int tanh_) {
  ALIGN16 float hidden[512];
  linear(A, x, hidden);
  if (tanh_)
    tanh_vec(hidden, tensors[A].rows);
  linear(B, hidden, out);
}

static void run_block_single(int block, float *x, float *v0, int first,
                             const uint8_t *oldBase, uint8_t *newBase,
                             int commit, int compact) {
  int *p = plan[block];
  ALIGN16 float normalized[128], diff[128], inbuf[128], r[128], k[128], v[128],
      ks[4], vs[4], a[128], g[128], w[128], kd[128], out[128], y[128],
      channel[128], hidden[512], tmp[128];
  norm_vec(p[LN], x, normalized, 1, 1e-5f);
  const float *lerp = tensors[p[LERP]].w;
  const int hasPrev = oldBase != 0;
  if (hasPrev)
    sub_vec128((const float *)oldBase, normalized, diff);
  const float *inp;
  if (hasPrev) {
    lerp_from_diff(normalized, diff, lerp + 0 * 128, inbuf);
    inp = inbuf;
  } else
    inp = normalized;
  linear(p[R], inp, r);
  if (hasPrev)
    lerp_from_diff(normalized, diff, lerp + 1 * 128, inbuf);
  linear(p[K], inp, k);
  if (hasPrev)
    lerp_from_diff(normalized, diff, lerp + 2 * 128, inbuf);
  linear(p[V], inp, v);
  if (first)
    memcpy(v0, v, sizeof(v));
  else {
    lora_single(p[VA], p[VB], inp, tmp, 0);
    sig_vec(tmp, 128);
    for (int i = 0; i < 128; i += 4) {
      v128_t vv = wasm_v128_load(v + i);
      v128_t v0v = wasm_v128_load(v0 + i);
      wasm_v128_store(
          v + i,
          MADD(wasm_f32x4_sub(v0v, vv), wasm_v128_load(tmp + i), vv));
    }
  }
  if (hasPrev)
    lerp_from_diff(normalized, diff, lerp + 6 * 128, inbuf);
  linear(p[KS], inp, ks);
  sig_vec(ks, 4);
  if (hasPrev)
    lerp_from_diff(normalized, diff, lerp + 7 * 128, inbuf);
  linear(p[VS], inp, vs);
  sig_vec(vs, 4);
  if (hasPrev)
    lerp_from_diff(normalized, diff, lerp + 4 * 128, inbuf);
  lora_single(p[AA], p[AB], inp, a, 0);
  sig_vec(a, 128);
  if (hasPrev)
    lerp_from_diff(normalized, diff, lerp + 5 * 128, inbuf);
  linear(p[GA], inp, hidden);
  sig_vec(hidden, tensors[p[GA]].rows);
  linear(p[GB], hidden, g);
  if (hasPrev)
    lerp_from_diff(normalized, diff, lerp + 3 * 128, inbuf);
  lora_single(p[DA], p[DB], inp, w, 1);
  decay_vec(w, 128);
  kv_norm_scale(k, v, kd, a, ks, vs);
  if (commit) {
    if (compact)
      wkv_update_i16(oldBase, newBase, r, k, v, w, a, kd, out);
    else
      wkv_update_f32(oldBase, newBase, r, k, v, w, a, kd, out);
  } else {
    if (compact)
      wkv_read_i16(oldBase, r, k, v, w, a, kd, out);
    else
      wkv_read_f32(oldBase, r, k, v, w, a, kd, out);
  }
  norm_vec(p[GN], out, y, 4, 64e-5f);
  bonus_and_gate(y, r, k, v, g, tensors[p[BONUS]].w);
  linear(p[O], y, tmp);
  add_inplace(x, tmp, 128);
  norm_vec(p[CLN], x, channel, 1, 1e-5f);
  const float *ck = tensors[p[CLERP]].w;
  if (hasPrev) {
    const float *prevCh =
        (const float *)(oldBase + (compact ? 9216u : 16896u));
    for (int j = 0; j < 128; j += 4) {
      v128_t cv = wasm_v128_load(channel + j);
      v128_t pv = wasm_v128_load(prevCh + j);
      wasm_v128_store(
          tmp + j, MADD(wasm_f32x4_sub(pv, cv), wasm_v128_load(ck + j), cv));
    }
    inp = tmp;
  } else
    inp = channel;
  linear(p[CK], inp, hidden);
  relu2_vec(hidden, tensors[p[CK]].rows);
  linear(p[CV], hidden, tmp);
  add_inplace(x, tmp, 128);
  if (commit) {
    memcpy(newBase, normalized, 128 * sizeof(float));
    memcpy(newBase + (compact ? 9216u : 16896u), channel, 128 * sizeof(float));
  }
}

static inline double logits_to_prob(const float *logits) {
  float max = logits[0];
  for (int i = 1; i < 4; i++)
    max = fmaxf(max, logits[i]);
  double sum = 0;
  for (int i = 0; i < 4; i++)
    sum += exp((double)logits[i] - max);
  double p = 1.0 - exp((double)logits[0] - max) / sum;
  return fmax(1e-5, fmin(1.0 - 1e-5, p));
}

EXPORT("run")
double run(const float *features, const uint32_t *oldState,
           const uint32_t *newState, int commit, int compactMask) {
  ALIGN16 float hidden[512], x[128], v0[128];
  linear(root[0], features, hidden);
  silu_vec(hidden, 512);
  norm_vec(root[1], hidden, hidden, 1, 1e-5f);
  linear(root[2], hidden, x);
  silu_vec(x, 128);
  static const int lengths[5] = {3, 4, 2, 3, 4};
  int block = 0;
  for (int m = 0; m < 5; m++) {
    int compact = (compactMask >> m) & 1;
    uint32_t stride = compact ? COMPACT_STATE_BYTES : F32_STATE_BYTES;
    uint32_t oldRoot = oldState[m];
    uint32_t newRoot = commit ? newState[m] : 0;
    for (int b = 0; b < lengths[m]; b++, block++) {
      const uint8_t *oldPtr =
          oldRoot ? (const uint8_t *)(uintptr_t)(oldRoot + (uint32_t)b * stride)
                  : 0;
      uint8_t *newPtr =
          commit ? (uint8_t *)(uintptr_t)(newRoot + (uint32_t)b * stride) : 0;
      run_block_single(block, x, v0, b == 0, oldPtr, newPtr, commit, compact);
    }
  }
  if (commit)
    return 0.0;
  norm_vec(root[3], x, x, 1, 1e-5f);
  linear(root[4], x, hidden);
  relu_vec(hidden, 512);
  ALIGN16 float logits[4];
  linear(root[5], hidden, logits);
  return logits_to_prob(logits);
}

/* ---- Layer-by-layer Batched GEMM Engine (predict_batch & retain_batch) ---- */

static ALIGN16 float B_x[MAX_BATCH * 128];
static ALIGN16 float B_v0[MAX_BATCH * 128];
static ALIGN16 float B_norm[MAX_BATCH * 128];
static ALIGN16 float B_diff[MAX_BATCH * 128];
static ALIGN16 float B_in[MAX_BATCH * 128];
static ALIGN16 float B_r[MAX_BATCH * 128];
static ALIGN16 float B_k[MAX_BATCH * 128];
static ALIGN16 float B_v[MAX_BATCH * 128];
static ALIGN16 float B_a[MAX_BATCH * 128];
static ALIGN16 float B_g[MAX_BATCH * 128];
static ALIGN16 float B_w[MAX_BATCH * 128];
static ALIGN16 float B_kd[MAX_BATCH * 128];
static ALIGN16 float B_out[MAX_BATCH * 128];
static ALIGN16 float B_tmp[MAX_BATCH * 512];
static ALIGN16 float B_ks[MAX_BATCH * 4];
static ALIGN16 float B_vs[MAX_BATCH * 4];
static ALIGN16 float B_wr[MAX_BATCH * 32];
static float B_dotkr[MAX_BATCH];
static float B_dotakr[MAX_BATCH];

static inline void batch_lerp(const float *lerpRow, int B) {
  for (int bi = 0; bi < B; bi++)
    lerp_from_diff(B_norm + bi * 128, B_diff + bi * 128, lerpRow,
                   B_in + bi * 128);
}

/* Shared-state F32 readout across B items (4 batch items per S-row load).
 * Used for Preset, Global, and single-deck batches where all items share S. */
static void wkv_read_f32_shared(const uint8_t *sharedBase, int B) {
  const float *S = (const float *)(sharedBase + 512);
  for (int h = 0; h < 4; h++) {
    int start = h * 32;
    for (int bi = 0; bi < B; bi++) {
      const float *rb = B_r + bi * 128 + start;
      const float *kb = B_k + bi * 128 + start;
      const float *wb = B_w + bi * 128 + start;
      const float *ab = B_a + bi * 128 + start;
      const float *kdb = B_kd + bi * 128 + start;
      float *wrb = B_wr + bi * 32;
      v128_t dk = wasm_f32x4_splat(0.0f), dak = dk;
      for (int j = 0; j < 32; j += 4) {
        v128_t rv = wasm_v128_load(rb + j);
        v128_t kv = wasm_v128_load(kb + j);
        v128_t kdv = wasm_v128_load(kdb + j);
        v128_t av = wasm_v128_load(ab + j);
        wasm_v128_store(wrb + j, wasm_f32x4_mul(wasm_v128_load(wb + j), rv));
        dk = MADD(kv, rv, dk);
        dak = MADD(wasm_f32x4_mul(av, kdv), rv, dak);
      }
      B_dotkr[bi] = sum4(dk);
      B_dotakr[bi] = sum4(dak);
    }
    const float *headS = S + h * 1024;
    int bi = 0;
    for (; bi + 3 < B; bi += 4) {
      const float *kd0 = B_kd + (bi + 0) * 128 + start;
      const float *kd1 = B_kd + (bi + 1) * 128 + start;
      const float *kd2 = B_kd + (bi + 2) * 128 + start;
      const float *kd3 = B_kd + (bi + 3) * 128 + start;
      const float *wr0 = B_wr + (bi + 0) * 32;
      const float *wr1 = B_wr + (bi + 1) * 32;
      const float *wr2 = B_wr + (bi + 2) * 32;
      const float *wr3 = B_wr + (bi + 3) * 32;
      float dk0 = B_dotkr[bi + 0], dak0 = B_dotakr[bi + 0];
      float dk1 = B_dotkr[bi + 1], dak1 = B_dotakr[bi + 1];
      float dk2 = B_dotkr[bi + 2], dak2 = B_dotakr[bi + 2];
      float dk3 = B_dotkr[bi + 3], dak3 = B_dotakr[bi + 3];
      float *o0 = B_out + (bi + 0) * 128 + start;
      float *o1 = B_out + (bi + 1) * 128 + start;
      float *o2 = B_out + (bi + 2) * 128 + start;
      float *o3 = B_out + (bi + 3) * 128 + start;
      const float *v0 = B_v + (bi + 0) * 128 + start;
      const float *v1 = B_v + (bi + 1) * 128 + start;
      const float *v2 = B_v + (bi + 2) * 128 + start;
      const float *v3 = B_v + (bi + 3) * 128 + start;
      for (int i = 0; i < 32; i++) {
        const float *sr = headS + i * 32;
        v128_t d0 = wasm_f32x4_splat(0.0f), r0 = d0;
        v128_t d1 = d0, r1 = d0, d2 = d0, r2 = d0, d3 = d0, r3 = d0;
        for (int j = 0; j < 32; j += 4) {
          v128_t sv = wasm_v128_load(sr + j);
          d0 = MADD(sv, wasm_v128_load(kd0 + j), d0);
          r0 = MADD(sv, wasm_v128_load(wr0 + j), r0);
          d1 = MADD(sv, wasm_v128_load(kd1 + j), d1);
          r1 = MADD(sv, wasm_v128_load(wr1 + j), r1);
          d2 = MADD(sv, wasm_v128_load(kd2 + j), d2);
          r2 = MADD(sv, wasm_v128_load(wr2 + j), r2);
          d3 = MADD(sv, wasm_v128_load(kd3 + j), d3);
          r3 = MADD(sv, wasm_v128_load(wr3 + j), r3);
        }
        o0[i] = sum4(r0) + v0[i] * dk0 - sum4(d0) * dak0;
        o1[i] = sum4(r1) + v1[i] * dk1 - sum4(d1) * dak1;
        o2[i] = sum4(r2) + v2[i] * dk2 - sum4(d2) * dak2;
        o3[i] = sum4(r3) + v3[i] * dk3 - sum4(d3) * dak3;
      }
    }
    for (; bi < B; bi++) {
      const float *kdb = B_kd + bi * 128 + start;
      const float *wrb = B_wr + bi * 32;
      float dk = B_dotkr[bi], dak = B_dotakr[bi];
      float *ob = B_out + bi * 128 + start;
      const float *vb = B_v + bi * 128 + start;
      for (int i = 0; i < 32; i++) {
        const float *sr = headS + i * 32;
        v128_t dot = wasm_f32x4_splat(0.0f), rd = dot;
        for (int j = 0; j < 32; j += 4) {
          v128_t sv = wasm_v128_load(sr + j);
          dot = MADD(sv, wasm_v128_load(kdb + j), dot);
          rd = MADD(sv, wasm_v128_load(wrb + j), rd);
        }
        ob[i] = sum4(rd) + vb[i] * dk - sum4(dot) * dak;
      }
    }
  }
}

static void run_block_batch(int block, int m, int b_idx, int B,
                            const uint32_t *oldStates,
                            const uint32_t *newStates, const int32_t *prevIdx,
                            int commit, int compact, int allSameOld) {
  int *p = plan[block];
  uint32_t stride = compact ? COMPACT_STATE_BYTES : F32_STATE_BYTES;
  uint32_t blockOff = (uint32_t)b_idx * stride;
  uint32_t chOff = compact ? 9216u : 16896u;

  /* 1. Time-mixer LayerNorm */
  for (int bi = 0; bi < B; bi++)
    norm_vec(p[LN], B_x + bi * 128, B_norm + bi * 128, 1, 1e-5f);

  /* 2. Precompute shifted - normalized for every item in the batch */
  int anyPrev = 0;
  for (int bi = 0; bi < B; bi++) {
    const float *norm = B_norm + bi * 128;
    const float *shifted = norm;
    int prev = commit ? prevIdx[bi * 5 + m] : -1;
    if (prev >= 0) {
      shifted = B_norm + prev * 128;
      anyPrev = 1;
    } else {
      uint32_t oldRoot = oldStates[bi * 5 + m];
      if (oldRoot) {
        shifted = (const float *)(uintptr_t)(oldRoot + blockOff);
        anyPrev = 1;
      }
    }
    if (shifted == norm)
      memset(B_diff + bi * 128, 0, 128 * sizeof(float));
    else
      sub_vec128(shifted, norm, B_diff + bi * 128);
  }

  /* 3. All Time-Mixer Linear Projections & LoRAs via batched GEMM */
  const float *lerp = tensors[p[LERP]].w;
  const float *src;
  if (anyPrev) {
    batch_lerp(lerp + 0 * 128, B);
    src = B_in;
  } else
    src = B_norm;
  linear_batch(p[R], src, B_r, B, 128, 128);

  if (anyPrev)
    batch_lerp(lerp + 1 * 128, B);
  linear_batch(p[K], src, B_k, B, 128, 128);

  if (anyPrev)
    batch_lerp(lerp + 2 * 128, B);
  linear_batch(p[V], src, B_v, B, 128, 128);

  if (b_idx == 0) {
    memcpy(B_v0, B_v, (size_t)B * 128 * sizeof(float));
  } else {
    int vRank = tensors[p[VA]].rows;
    linear_batch(p[VA], src, B_tmp, B, 128, vRank);
    linear_batch(p[VB], B_tmp, B_out, B, vRank, 128);
    sig_vec(B_out, B * 128);
    for (int i = 0; i < B * 128; i += 4) {
      v128_t vv = wasm_v128_load(B_v + i);
      v128_t v0v = wasm_v128_load(B_v0 + i);
      wasm_v128_store(
          B_v + i,
          MADD(wasm_f32x4_sub(v0v, vv), wasm_v128_load(B_out + i), vv));
    }
  }

  if (anyPrev)
    batch_lerp(lerp + 6 * 128, B);
  linear_batch(p[KS], src, B_ks, B, 128, 4);
  sig_vec(B_ks, B * 4);

  if (anyPrev)
    batch_lerp(lerp + 7 * 128, B);
  linear_batch(p[VS], src, B_vs, B, 128, 4);
  sig_vec(B_vs, B * 4);

  if (anyPrev)
    batch_lerp(lerp + 4 * 128, B);
  int aRank = tensors[p[AA]].rows;
  linear_batch(p[AA], src, B_tmp, B, 128, aRank);
  linear_batch(p[AB], B_tmp, B_a, B, aRank, 128);
  sig_vec(B_a, B * 128);

  if (anyPrev)
    batch_lerp(lerp + 5 * 128, B);
  int gRank = tensors[p[GA]].rows;
  linear_batch(p[GA], src, B_tmp, B, 128, gRank);
  sig_vec(B_tmp, B * gRank);
  linear_batch(p[GB], B_tmp, B_g, B, gRank, 128);

  if (anyPrev)
    batch_lerp(lerp + 3 * 128, B);
  int dRank = tensors[p[DA]].rows;
  linear_batch(p[DA], src, B_tmp, B, 128, dRank);
  tanh_vec(B_tmp, B * dRank);
  linear_batch(p[DB], B_tmp, B_w, B, dRank, 128);
  decay_vec(B_w, B * 128);

  /* 4. Per-head L2 norm + scaling */
  for (int bi = 0; bi < B; bi++)
    kv_norm_scale(B_k + bi * 128, B_v + bi * 128, B_kd + bi * 128,
                  B_a + bi * 128, B_ks + bi * 4, B_vs + bi * 4);

  /* 5. WKV recurrence (shared-state readout, per-item readout, or sequential
   * commit) */
  if (!commit) {
    if (allSameOld && !compact) {
      uint32_t rootPtr = oldStates[m];
      if (rootPtr)
        wkv_read_f32_shared((const uint8_t *)(uintptr_t)(rootPtr + blockOff),
                            B);
      else
        for (int bi = 0; bi < B; bi++)
          wkv_read_zero(B_r + bi * 128, B_k + bi * 128, B_v + bi * 128,
                        B_out + bi * 128);
    } else if (compact) {
      for (int bi = 0; bi < B; bi++) {
        uint32_t oldRoot = oldStates[bi * 5 + m];
        const uint8_t *oldPtr =
            oldRoot ? (const uint8_t *)(uintptr_t)(oldRoot + blockOff) : 0;
        wkv_read_i16(oldPtr, B_r + bi * 128, B_k + bi * 128, B_v + bi * 128,
                     B_w + bi * 128, B_a + bi * 128, B_kd + bi * 128,
                     B_out + bi * 128);
      }
    } else {
      for (int bi = 0; bi < B; bi++) {
        uint32_t oldRoot = oldStates[bi * 5 + m];
        const uint8_t *oldPtr =
            oldRoot ? (const uint8_t *)(uintptr_t)(oldRoot + blockOff) : 0;
        wkv_read_f32(oldPtr, B_r + bi * 128, B_k + bi * 128, B_v + bi * 128,
                     B_w + bi * 128, B_a + bi * 128, B_kd + bi * 128,
                     B_out + bi * 128);
      }
    }
  } else {
    for (int bi = 0; bi < B; bi++) {
      uint32_t newRoot = newStates[bi * 5 + m];
      uint8_t *dstPtr = (uint8_t *)(uintptr_t)(newRoot + blockOff);
      int hasPrevState = (prevIdx[bi * 5 + m] >= 0) || (oldStates[bi * 5 + m] != 0);
      const uint8_t *srcPtr = hasPrevState ? dstPtr : 0;
      if (compact)
        wkv_update_i16(srcPtr, dstPtr, B_r + bi * 128, B_k + bi * 128,
                       B_v + bi * 128, B_w + bi * 128, B_a + bi * 128,
                       B_kd + bi * 128, B_out + bi * 128);
      else
        wkv_update_f32(srcPtr, dstPtr, B_r + bi * 128, B_k + bi * 128,
                       B_v + bi * 128, B_w + bi * 128, B_a + bi * 128,
                       B_kd + bi * 128, B_out + bi * 128);
    }
  }

  /* 6. GroupNorm + Bonus + Gating + W_o GEMM + Residual */
  const float *bonus = tensors[p[BONUS]].w;
  for (int bi = 0; bi < B; bi++) {
    norm_vec(p[GN], B_out + bi * 128, B_in + bi * 128, 4, 64e-5f);
    bonus_and_gate(B_in + bi * 128, B_r + bi * 128, B_k + bi * 128,
                   B_v + bi * 128, B_g + bi * 128, bonus);
  }
  linear_batch(p[O], B_in, B_out, B, 128, 128);
  add_inplace(B_x, B_out, B * 128);

  /* 7. Channel Mixer (reuse B_r to store channel-normed vectors) */
  for (int bi = 0; bi < B; bi++)
    norm_vec(p[CLN], B_x + bi * 128, B_r + bi * 128, 1, 1e-5f);
  const float *ck = tensors[p[CLERP]].w;
  if (anyPrev) {
    for (int bi = 0; bi < B; bi++) {
      const float *ch = B_r + bi * 128;
      const float *prevCh = ch;
      int prev = commit ? prevIdx[bi * 5 + m] : -1;
      if (prev >= 0) {
        prevCh = B_r + prev * 128;
      } else {
        uint32_t oldRoot = oldStates[bi * 5 + m];
        if (oldRoot)
          prevCh = (const float *)(uintptr_t)(oldRoot + blockOff + chOff);
      }
      if (prevCh == ch) {
        memcpy(B_in + bi * 128, ch, 128 * sizeof(float));
      } else {
        float *dst = B_in + bi * 128;
        for (int j = 0; j < 128; j += 4) {
          v128_t cv = wasm_v128_load(ch + j);
          v128_t pv = wasm_v128_load(prevCh + j);
          wasm_v128_store(
              dst + j, MADD(wasm_f32x4_sub(pv, cv), wasm_v128_load(ck + j), cv));
        }
      }
    }
    src = B_in;
  } else
    src = B_r;
  int cRows = tensors[p[CK]].rows;
  linear_batch(p[CK], src, B_tmp, B, 128, cRows);
  relu2_vec(B_tmp, B * cRows);
  linear_batch(p[CV], B_tmp, B_out, B, cRows, 128);
  add_inplace(B_x, B_out, B * 128);

  /* 8. Commit final time & channel vectors in chronological order */
  if (commit) {
    for (int bi = 0; bi < B; bi++) {
      uint8_t *dstPtr =
          (uint8_t *)(uintptr_t)(newStates[bi * 5 + m] + blockOff);
      memcpy(dstPtr, B_norm + bi * 128, 128 * sizeof(float));
      memcpy(dstPtr + chOff, B_r + bi * 128, 128 * sizeof(float));
    }
  }
}

EXPORT("predict_batch")
void predict_batch(const float *features, const uint32_t *oldStates,
                   double *outProbs, int B, int compactMask) {
  if (B <= 0)
    return;
  if (B > MAX_BATCH)
    __builtin_trap();
  linear_batch(root[0], features, B_tmp, B, 92, 512);
  for (int bi = 0; bi < B; bi++) {
    float *h = B_tmp + bi * 512;
    silu_vec(h, 512);
    norm_vec(root[1], h, h, 1, 1e-5f);
  }
  linear_batch(root[2], B_tmp, B_x, B, 512, 128);
  silu_vec(B_x, B * 128);

  static const int lengths[5] = {3, 4, 2, 3, 4};
  int block = 0;
  for (int m = 0; m < 5; m++) {
    int compact = (compactMask >> m) & 1;
    uint32_t firstPtr = oldStates[m];
    int allSame = 1;
    for (int bi = 1; bi < B; bi++) {
      if (oldStates[bi * 5 + m] != firstPtr) {
        allSame = 0;
        break;
      }
    }
    for (int b = 0; b < lengths[m]; b++, block++)
      run_block_batch(block, m, b, B, oldStates, 0, 0, 0, compact, allSame);
  }

  for (int bi = 0; bi < B; bi++)
    norm_vec(root[3], B_x + bi * 128, B_x + bi * 128, 1, 1e-5f);
  linear_batch(root[4], B_x, B_tmp, B, 128, 512);
  for (int bi = 0; bi < B; bi++)
    relu_vec(B_tmp + bi * 512, 512);
  linear_batch(root[5], B_tmp, B_ks, B, 512, 4);
  for (int bi = 0; bi < B; bi++)
    outProbs[bi] = logits_to_prob(B_ks + bi * 4);
}

EXPORT("retain_batch")
void retain_batch(const float *features, const uint32_t *oldStates,
                  const uint32_t *newStates, const int32_t *prevIdx, int B,
                  int compactMask) {
  if (B <= 0)
    return;
  if (B > MAX_BATCH)
    __builtin_trap();
  linear_batch(root[0], features, B_tmp, B, 92, 512);
  for (int bi = 0; bi < B; bi++) {
    float *h = B_tmp + bi * 512;
    silu_vec(h, 512);
    norm_vec(root[1], h, h, 1, 1e-5f);
  }
  linear_batch(root[2], B_tmp, B_x, B, 512, 128);
  silu_vec(B_x, B * 128);

  static const int lengths[5] = {3, 4, 2, 3, 4};
  int block = 0;
  for (int m = 0; m < 5; m++) {
    int compact = (compactMask >> m) & 1;
    for (int b = 0; b < lengths[m]; b++, block++)
      run_block_batch(block, m, b, B, oldStates, newStates, prevIdx, 1, compact,
                      0);
  }
}
