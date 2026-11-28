#include <wasm_simd128.h>
#define EXPORT(name) __attribute__((export_name(name)))
#ifdef RWKV_FMA
#define MADD(a, b, c) wasm_f32x4_relaxed_madd(a, b, c)
#else
#define MADD(a, b, c) wasm_f32x4_add(c, wasm_f32x4_mul(a, b))
#endif
static inline float kernel_sum4(v128_t s) {
  v128_t t = wasm_f32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  t = wasm_f32x4_add(t, wasm_i32x4_shuffle(t, t, 1, 0, 3, 2));
  return wasm_f32x4_extract_lane(t, 0);
}
EXPORT("linear_rows4")
void linear_rows4(const float *w, const float *x, float *out, int rows,
                  int cols) {
  for (int row = 0; row < rows; row += 4) {
    v128_t a = wasm_f32x4_splat(0), b = a, c = a, d = a;
    const float *p = w + row * cols;
    for (int j = 0; j < cols; j += 4) {
      v128_t v = wasm_v128_load(x + j);
      a = MADD(wasm_v128_load(p + j), v, a);
      b = MADD(wasm_v128_load(p + cols + j), v, b);
      c = MADD(wasm_v128_load(p + 2 * cols + j), v, c);
      d = MADD(wasm_v128_load(p + 3 * cols + j), v, d);
    }
    out[row] = kernel_sum4(a);
    out[row + 1] = kernel_sum4(b);
    out[row + 2] = kernel_sum4(c);
    out[row + 3] = kernel_sum4(d);
  }
}
EXPORT("linear_rows8")
void linear_rows8(const float *w, const float *x, float *out, int rows,
                  int cols) {
  for (int row = 0; row < rows; row += 8) {
    v128_t a = wasm_f32x4_splat(0), b = a, c = a, d = a, e = a, f = a, g = a,
           h = a;
    const float *p = w + row * cols;
    for (int j = 0; j < cols; j += 4) {
      v128_t v = wasm_v128_load(x + j);
      a = MADD(wasm_v128_load(p + j), v, a);
      b = MADD(wasm_v128_load(p + cols + j), v, b);
      c = MADD(wasm_v128_load(p + 2 * cols + j), v, c);
      d = MADD(wasm_v128_load(p + 3 * cols + j), v, d);
      e = MADD(wasm_v128_load(p + 4 * cols + j), v, e);
      f = MADD(wasm_v128_load(p + 5 * cols + j), v, f);
      g = MADD(wasm_v128_load(p + 6 * cols + j), v, g);
      h = MADD(wasm_v128_load(p + 7 * cols + j), v, h);
    }
    out[row] = kernel_sum4(a);
    out[row + 1] = kernel_sum4(b);
    out[row + 2] = kernel_sum4(c);
    out[row + 3] = kernel_sum4(d);
    out[row + 4] = kernel_sum4(e);
    out[row + 5] = kernel_sum4(f);
    out[row + 6] = kernel_sum4(g);
    out[row + 7] = kernel_sum4(h);
  }
}
EXPORT("linear_packed8")
void linear_packed8(const float *w, const float *x, float *out, int rows,
                    int cols) {
  for (int row = 0; row < rows; row += 8) {
    v128_t a = wasm_f32x4_splat(0), b = a;
    const float *p = w + row * cols;
    for (int j = 0; j < cols; j++, p += 8) {
      v128_t v = wasm_f32x4_splat(x[j]);
      a = MADD(wasm_v128_load(p), v, a);
      b = MADD(wasm_v128_load(p + 4), v, b);
    }
    wasm_v128_store(out + row, a);
    wasm_v128_store(out + row + 4, b);
  }
}
EXPORT("linear_packed16")
void linear_packed16(const float *w, const float *x, float *out, int rows,
                     int cols) {
  for (int row = 0; row < rows; row += 16) {
    v128_t a = wasm_f32x4_splat(0), b = a, c = a, d = a;
    const float *p = w + row * cols;
    for (int j = 0; j < cols; j++, p += 16) {
      v128_t v = wasm_f32x4_splat(x[j]);
      a = MADD(wasm_v128_load(p), v, a);
      b = MADD(wasm_v128_load(p + 4), v, b);
      c = MADD(wasm_v128_load(p + 8), v, c);
      d = MADD(wasm_v128_load(p + 12), v, d);
    }
    wasm_v128_store(out + row, a);
    wasm_v128_store(out + row + 4, b);
    wasm_v128_store(out + row + 8, c);
    wasm_v128_store(out + row + 12, d);
  }
}

/* Bias-fused GEMV and batched GEMM microkernels used by model.c. */
static void gemm_packed16(const float *w, const float *bias, const float *X,
                          float *Out, int rows, int cols, int B, int x_stride,
                          int out_stride) {
  for (int row = 0; row < rows; row += 16) {
    v128_t b0 = bias ? wasm_v128_load(bias + row) : wasm_f32x4_splat(0);
    v128_t b1 = bias ? wasm_v128_load(bias + row + 4) : wasm_f32x4_splat(0);
    v128_t b2 = bias ? wasm_v128_load(bias + row + 8) : wasm_f32x4_splat(0);
    v128_t b3 = bias ? wasm_v128_load(bias + row + 12) : wasm_f32x4_splat(0);
    const float *wp = w + row * cols;
    int bi = 0;
    for (; bi + 3 < B; bi += 4) {
      v128_t a0 = b0, a1 = b1, a2 = b2, a3 = b3;
      v128_t c0 = b0, c1 = b1, c2 = b2, c3 = b3;
      v128_t d0 = b0, d1 = b1, d2 = b2, d3 = b3;
      v128_t e0 = b0, e1 = b1, e2 = b2, e3 = b3;
      const float *p = wp;
      const float *x0 = X + bi * x_stride;
      const float *x1 = x0 + x_stride;
      const float *x2 = x1 + x_stride;
      const float *x3 = x2 + x_stride;
      for (int j = 0; j < cols; j++, p += 16) {
        v128_t vx0 = wasm_f32x4_splat(x0[j]);
        v128_t vx1 = wasm_f32x4_splat(x1[j]);
        v128_t vx2 = wasm_f32x4_splat(x2[j]);
        v128_t vx3 = wasm_f32x4_splat(x3[j]);
        v128_t wv = wasm_v128_load(p);
        a0 = MADD(wv, vx0, a0);
        c0 = MADD(wv, vx1, c0);
        d0 = MADD(wv, vx2, d0);
        e0 = MADD(wv, vx3, e0);
        wv = wasm_v128_load(p + 4);
        a1 = MADD(wv, vx0, a1);
        c1 = MADD(wv, vx1, c1);
        d1 = MADD(wv, vx2, d1);
        e1 = MADD(wv, vx3, e1);
        wv = wasm_v128_load(p + 8);
        a2 = MADD(wv, vx0, a2);
        c2 = MADD(wv, vx1, c2);
        d2 = MADD(wv, vx2, d2);
        e2 = MADD(wv, vx3, e2);
        wv = wasm_v128_load(p + 12);
        a3 = MADD(wv, vx0, a3);
        c3 = MADD(wv, vx1, c3);
        d3 = MADD(wv, vx2, d3);
        e3 = MADD(wv, vx3, e3);
      }
      float *o0 = Out + bi * out_stride + row;
      wasm_v128_store(o0, a0);
      wasm_v128_store(o0 + 4, a1);
      wasm_v128_store(o0 + 8, a2);
      wasm_v128_store(o0 + 12, a3);
      float *o1 = o0 + out_stride;
      wasm_v128_store(o1, c0);
      wasm_v128_store(o1 + 4, c1);
      wasm_v128_store(o1 + 8, c2);
      wasm_v128_store(o1 + 12, c3);
      float *o2 = o1 + out_stride;
      wasm_v128_store(o2, d0);
      wasm_v128_store(o2 + 4, d1);
      wasm_v128_store(o2 + 8, d2);
      wasm_v128_store(o2 + 12, d3);
      float *o3 = o2 + out_stride;
      wasm_v128_store(o3, e0);
      wasm_v128_store(o3 + 4, e1);
      wasm_v128_store(o3 + 8, e2);
      wasm_v128_store(o3 + 12, e3);
    }
    for (; bi < B; bi++) {
      v128_t a0 = b0, a1 = b1, a2 = b2, a3 = b3;
      const float *p = wp;
      const float *x0 = X + bi * x_stride;
      for (int j = 0; j < cols; j++, p += 16) {
        v128_t v = wasm_f32x4_splat(x0[j]);
        a0 = MADD(wasm_v128_load(p), v, a0);
        a1 = MADD(wasm_v128_load(p + 4), v, a1);
        a2 = MADD(wasm_v128_load(p + 8), v, a2);
        a3 = MADD(wasm_v128_load(p + 12), v, a3);
      }
      float *o0 = Out + bi * out_stride + row;
      wasm_v128_store(o0, a0);
      wasm_v128_store(o0 + 4, a1);
      wasm_v128_store(o0 + 8, a2);
      wasm_v128_store(o0 + 12, a3);
    }
  }
}

static void gemm_packed8(const float *w, const float *bias, const float *X,
                         float *Out, int rows, int cols, int B, int x_stride,
                         int out_stride) {
  for (int row = 0; row < rows; row += 8) {
    v128_t b0 = bias ? wasm_v128_load(bias + row) : wasm_f32x4_splat(0);
    v128_t b1 = bias ? wasm_v128_load(bias + row + 4) : wasm_f32x4_splat(0);
    const float *wp = w + row * cols;
    int bi = 0;
    for (; bi + 3 < B; bi += 4) {
      v128_t a0 = b0, a1 = b1;
      v128_t c0 = b0, c1 = b1;
      v128_t d0 = b0, d1 = b1;
      v128_t e0 = b0, e1 = b1;
      const float *p = wp;
      const float *x0 = X + bi * x_stride;
      const float *x1 = x0 + x_stride;
      const float *x2 = x1 + x_stride;
      const float *x3 = x2 + x_stride;
      for (int j = 0; j < cols; j++, p += 8) {
        v128_t vx0 = wasm_f32x4_splat(x0[j]);
        v128_t vx1 = wasm_f32x4_splat(x1[j]);
        v128_t vx2 = wasm_f32x4_splat(x2[j]);
        v128_t vx3 = wasm_f32x4_splat(x3[j]);
        v128_t w0 = wasm_v128_load(p);
        v128_t w1 = wasm_v128_load(p + 4);
        a0 = MADD(w0, vx0, a0);
        c0 = MADD(w0, vx1, c0);
        d0 = MADD(w0, vx2, d0);
        e0 = MADD(w0, vx3, e0);
        a1 = MADD(w1, vx0, a1);
        c1 = MADD(w1, vx1, c1);
        d1 = MADD(w1, vx2, d1);
        e1 = MADD(w1, vx3, e1);
      }
      float *o0 = Out + bi * out_stride + row;
      wasm_v128_store(o0, a0);
      wasm_v128_store(o0 + 4, a1);
      float *o1 = o0 + out_stride;
      wasm_v128_store(o1, c0);
      wasm_v128_store(o1 + 4, c1);
      float *o2 = o1 + out_stride;
      wasm_v128_store(o2, d0);
      wasm_v128_store(o2 + 4, d1);
      float *o3 = o2 + out_stride;
      wasm_v128_store(o3, e0);
      wasm_v128_store(o3 + 4, e1);
    }
    for (; bi < B; bi++) {
      v128_t a0 = b0, a1 = b1;
      const float *p = wp;
      const float *x0 = X + bi * x_stride;
      for (int j = 0; j < cols; j++, p += 8) {
        v128_t v = wasm_f32x4_splat(x0[j]);
        a0 = MADD(wasm_v128_load(p), v, a0);
        a1 = MADD(wasm_v128_load(p + 4), v, a1);
      }
      float *o0 = Out + bi * out_stride + row;
      wasm_v128_store(o0, a0);
      wasm_v128_store(o0 + 4, a1);
    }
  }
}

static void gemm_rows4(const float *w, const float *bias, const float *X,
                       float *Out, int rows, int cols, int B, int x_stride,
                       int out_stride) {
  for (int row = 0; row < rows; row += 4) {
    const float *p0 = w + row * cols;
    const float *p1 = p0 + cols;
    const float *p2 = p1 + cols;
    const float *p3 = p2 + cols;
    float b0 = bias ? bias[row] : 0.0f;
    float b1 = bias ? bias[row + 1] : 0.0f;
    float b2 = bias ? bias[row + 2] : 0.0f;
    float b3 = bias ? bias[row + 3] : 0.0f;
    int bi = 0;
    for (; bi + 1 < B; bi += 2) {
      v128_t a0 = wasm_f32x4_splat(0), a1 = a0, a2 = a0, a3 = a0;
      v128_t c0 = a0, c1 = a0, c2 = a0, c3 = a0;
      const float *x0 = X + bi * x_stride;
      const float *x1 = x0 + x_stride;
      for (int j = 0; j < cols; j += 4) {
        v128_t v0 = wasm_v128_load(x0 + j);
        v128_t v1 = wasm_v128_load(x1 + j);
        v128_t w0 = wasm_v128_load(p0 + j);
        a0 = MADD(w0, v0, a0);
        c0 = MADD(w0, v1, c0);
        v128_t w1 = wasm_v128_load(p1 + j);
        a1 = MADD(w1, v0, a1);
        c1 = MADD(w1, v1, c1);
        v128_t w2 = wasm_v128_load(p2 + j);
        a2 = MADD(w2, v0, a2);
        c2 = MADD(w2, v1, c2);
        v128_t w3 = wasm_v128_load(p3 + j);
        a3 = MADD(w3, v0, a3);
        c3 = MADD(w3, v1, c3);
      }
      float *o0 = Out + bi * out_stride + row;
      o0[0] = kernel_sum4(a0) + b0;
      o0[1] = kernel_sum4(a1) + b1;
      o0[2] = kernel_sum4(a2) + b2;
      o0[3] = kernel_sum4(a3) + b3;
      float *o1 = o0 + out_stride;
      o1[0] = kernel_sum4(c0) + b0;
      o1[1] = kernel_sum4(c1) + b1;
      o1[2] = kernel_sum4(c2) + b2;
      o1[3] = kernel_sum4(c3) + b3;
    }
    for (; bi < B; bi++) {
      v128_t a0 = wasm_f32x4_splat(0), a1 = a0, a2 = a0, a3 = a0;
      const float *x0 = X + bi * x_stride;
      for (int j = 0; j < cols; j += 4) {
        v128_t v0 = wasm_v128_load(x0 + j);
        a0 = MADD(wasm_v128_load(p0 + j), v0, a0);
        a1 = MADD(wasm_v128_load(p1 + j), v0, a1);
        a2 = MADD(wasm_v128_load(p2 + j), v0, a2);
        a3 = MADD(wasm_v128_load(p3 + j), v0, a3);
      }
      float *o0 = Out + bi * out_stride + row;
      o0[0] = kernel_sum4(a0) + b0;
      o0[1] = kernel_sum4(a1) + b1;
      o0[2] = kernel_sum4(a2) + b2;
      o0[3] = kernel_sum4(a3) + b3;
    }
  }
}
