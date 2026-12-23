// beast-metal Stage-2 kernels (L33-39 dense + output.weight).
// Compiled AOT by build.rs: xcrun -sdk macosx metal -std=metal3.2
// (bfloat type available; `double` is NOT supported in Metal on Apple
// Silicon, so reductions that the CPU reference does in f64 are done
// here in sequential f32 — see NOTES_N3_4.md).
//
// Param convention: every kernel takes `device const uint *params` as its
// last buffer; each kernel documents its layout. All reductions run in
// ascending k with a single f32 accumulator (no FMA-reliant tricks, no
// tree reductions except the fixed-order threadgroup reductions in the
// top-k / min-max kernels).

#include <metal_stdlib>
using namespace metal;

union FloatBits { uint u; float f; };

static float half_bits_to_float(uint h) {
  uint sign = (h & 0x8000u) << 16;
  uint exp = (h >> 10) & 0x1fu;
  uint mant = h & 0x3ffu;
  FloatBits fb;
  if (exp == 0) {
    fb.u = (mant == 0) ? sign : (sign | (mant << 13));
    return fb.f;
  }
  if (exp == 31) {
    fb.u = sign | (0x7f800000u | (mant << 13));
    return fb.f;
  }
  fb.u = sign | ((exp + 112u) << 23) | (mant << 13);
  return fb.f;
}

static float uint_bits_to_float(uint u) {
  FloatBits fb;
  fb.u = u;
  return fb.f;
}

static float bf16_bits_to_float(uint b) {
  FloatBits fb;
  fb.u = b << 16;
  return fb.f;
}

static int s8_from_uchar(uchar v) { return v >= 128 ? int(v) - 256 : int(v); }

static uint load_u16_le(const device uchar *p) { return uint(p[0]) | (uint(p[1]) << 8); }
static uint load_u32_le(const device uchar *p) {
  return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

// params: [m, n_rows, n_cols]
kernel void gemm_f32(const device float *w [[buffer(0)]], const device float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], const device uint *params [[buffer(3)]],
                     const uint tid [[thread_position_in_grid]]) {
  const uint m = params[0], n_rows = params[1], n_cols = params[2];
  if (tid >= m * n_rows) return;
  const uint mi = tid / n_rows;
  const uint r = tid % n_rows;
  const device float *wrow = w + uint(r) * n_cols;
  const device float *xrow = x + mi * n_cols;
  float acc = 0.0f;
  for (uint k = 0; k < n_cols; ++k) {
    acc += wrow[k] * xrow[k];
  }
  y[mi * n_rows + r] = acc;
}

// params: [m, n_rows, n_cols]; w/x are bf16 bit patterns, y is f32.
// Both operands are rounded to bf16 first (as in beast-native's BF16 dot).
kernel void gemm_bf16(const device ushort *w [[buffer(0)]], const device ushort *x [[buffer(1)]],
                      device float *y [[buffer(2)]], const device uint *params [[buffer(3)]],
                      const uint tid [[thread_position_in_grid]]) {
  const uint m = params[0], n_rows = params[1], n_cols = params[2];
  if (tid >= m * n_rows) return;
  const uint mi = tid / n_rows;
  const uint r = tid % n_rows;
  float acc = 0.0f;
  for (uint k = 0; k < n_cols; ++k) {
    acc += bf16_bits_to_float(w[uint(r) * n_cols + k]) * bf16_bits_to_float(x[mi * n_cols + k]);
  }
  y[mi * n_rows + r] = acc;
}

// Q8_0 weights: 34-byte blocks (fp16 d @0, int8 qs[32] @2).
// Activation is pre-quantized Q8_0: act_qs int8 [m, n_cols] (as uchar bits),
// act_d f32 [m, n_blocks] (fp16 already decoded on the host).
// params: [m, n_rows, n_cols]
kernel void gemm_q8_0(const device uchar *w [[buffer(0)]], const device uchar *act_qs [[buffer(1)]],
                      const device float *act_d [[buffer(2)]], device float *y [[buffer(3)]],
                      const device uint *params [[buffer(4)]],
                      const uint tid [[thread_position_in_grid]]) {
  const uint m = params[0], n_rows = params[1], n_cols = params[2];
  const uint n_blocks = n_cols / 32u;
  if (tid >= m * n_rows) return;
  const uint mi = tid / n_rows;
  const uint r = tid % n_rows;
  const device uchar *wrow = w + uint(r) * n_blocks * 34u;
  const device uchar *arow = act_qs + mi * n_cols;
  float sumf = 0.0f;
  for (uint b = 0; b < n_blocks; ++b) {
    const device uchar *wb = wrow + b * 34u;
    int sumi = 0;
    for (uint j = 0; j < 32; ++j) {
      sumi += s8_from_uchar(wb[2 + j]) * s8_from_uchar(arow[b * 32u + j]);
    }
    float dw = half_bits_to_float(load_u16_le(wb));
    sumf += float(sumi) * (dw * act_d[mi * n_blocks + b]);
  }
  y[mi * n_rows + r] = sumf;
}

// Q6_K weights: 210-byte blocks (ql[128] @0, qh[64] @128, int8 scales[16] @192,
// fp16 d @208). Activation is Q8_K: act_qs int8 [m, n_cols], act_d f32 [m, n_blocks].
// Reconstructs the signed 6-bit values, then accumulates one integer sum per
// 16-element scale group — algebraically identical to beast-native's
// dot_q6_k (8-lane aux32 grouping), differing only in f32 rounding stage.
// params: [m, n_rows, n_cols]
kernel void gemm_q6_k(const device uchar *w [[buffer(0)]], const device uchar *act_qs [[buffer(1)]],
                      const device float *act_d [[buffer(2)]], device float *y [[buffer(3)]],
                      const device uint *params [[buffer(4)]],
                      const uint tid [[thread_position_in_grid]]) {
  const uint m = params[0], n_rows = params[1], n_cols = params[2];
  const uint n_blocks = n_cols / 256u;
  if (tid >= m * n_rows) return;
  const uint mi = tid / n_rows;
  const uint r = tid % n_rows;
  const device uchar *wrow = w + uint(r) * n_blocks * 210u;
  const device uchar *arow = act_qs + mi * n_cols;
  float sumf = 0.0f;
  for (uint b = 0; b < n_blocks; ++b) {
    const device uchar *wb = wrow + b * 210u;
    int q6[256];
    uint q4o = 0, qho = 128, ao = 0;
    for (int pass = 0; pass < 2; ++pass) {
      for (uint l = 0; l < 32; ++l) {
        q6[ao + l] = int(uint(wb[q4o + l]) & 0xFu) | (int((uint(wb[qho + l]) & 3u) << 4));
        q6[ao + l + 32] = int(uint(wb[q4o + l + 32]) & 0xFu) | (int(((uint(wb[qho + l]) >> 2) & 3u) << 4));
        q6[ao + l + 64] = int(uint(wb[q4o + l]) >> 4) | (int(((uint(wb[qho + l]) >> 4) & 3u) << 4));
        q6[ao + l + 96] = int(uint(wb[q4o + l + 32]) >> 4) | (int(((uint(wb[qho + l]) >> 6) & 3u) << 4));
      }
      q4o += 64;
      qho += 32;
      ao += 128;
    }
    // q6 currently holds raw 0..63 values; subtract 32.
    for (uint l = 0; l < 256; ++l) q6[l] -= 32;
    float d = half_bits_to_float(load_u16_le(wb + 208)) * act_d[mi * n_blocks + b];
    for (uint g = 0; g < 16; ++g) {
      int scale = s8_from_uchar(wb[192 + g]);
      int isum = 0;
      for (uint l = 0; l < 16; ++l) {
        isum += s8_from_uchar(arow[b * 256u + g * 16u + l]) * q6[g * 16u + l];
      }
      sumf += d * float(scale * isum);
    }
  }
  y[mi * n_rows + r] = sumf;
}

// Q5_K weights: 176-byte blocks (fp16 d @0, fp16 dmin @2, scales[12] @4,
// qh[32] @16, qs[128] @48). Activation Q8_K as in gemm_q6_k.
// Reconstructs 5-bit values, then accumulates one integer (value, act)
// sum and one act sum per 32-element scale/min group — algebraically
// identical to beast-native's dot_q5_k.
// params: [m, n_rows, n_cols]
kernel void gemm_q5_k(const device uchar *w [[buffer(0)]], const device uchar *act_qs [[buffer(1)]],
                      const device float *act_d [[buffer(2)]], device float *y [[buffer(3)]],
                      const device uint *params [[buffer(4)]],
                      const uint tid [[thread_position_in_grid]]) {
  const uint m = params[0], n_rows = params[1], n_cols = params[2];
  const uint n_blocks = n_cols / 256u;
  if (tid >= m * n_rows) return;
  const uint mi = tid / n_rows;
  const uint r = tid % n_rows;
  const device uchar *wrow = w + uint(r) * n_blocks * 176u;
  const device uchar *arow = act_qs + mi * n_cols;
  float sumf = 0.0f;
  for (uint b = 0; b < n_blocks; ++b) {
    const device uchar *wb = wrow + b * 176u;
    int v[256];
    uint q4o = 0, ao = 0;
    uint mmask = 1;
    for (uint j = 0; j < 4; ++j) {
      for (uint l = 0; l < 32; ++l) v[ao + l] = int(uint(wb[48 + q4o + l]) & 0xFu);
      for (uint l = 0; l < 32; ++l) {
        if (wb[16 + l] & mmask) v[ao + l] += 16;
      }
      ao += 32;
      mmask <<= 1;
      for (uint l = 0; l < 32; ++l) v[ao + l] = int(uint(wb[48 + q4o + l]) >> 4);
      for (uint l = 0; l < 32; ++l) {
        if (wb[16 + l] & mmask) v[ao + l] += 16;
      }
      ao += 32;
      mmask <<= 1;
      q4o += 32;
    }
    // Unpack 12 packed scale/min bytes (ggml unpack_k_scales dance).
    const device uchar *s12 = wb + 4;
    uint utmp0 = load_u32_le(s12);
    uint utmp1 = load_u32_le(s12 + 4);
    uint utmp2 = load_u32_le(s12 + 8);
    uint utmp3 = ((utmp2 >> 4) & 0x0f0f0f0fu) | (((utmp1 >> 6) & 0x03030303u) << 4);
    uint uaux = utmp1 & 0x3f3f3f3fu;
    utmp1 = (utmp2 & 0x0f0f0f0fu) | (((utmp0 >> 6) & 0x03030303u) << 4);
    utmp2 = uaux;
    utmp0 &= 0x3f3f3f3fu;
    uint scales[8];
    uint mins[8];
    scales[0] = utmp0 & 0xffu; scales[1] = (utmp0 >> 8) & 0xffu;
    scales[2] = (utmp0 >> 16) & 0xffu; scales[3] = (utmp0 >> 24) & 0xffu;
    scales[4] = utmp1 & 0xffu; scales[5] = (utmp1 >> 8) & 0xffu;
    scales[6] = (utmp1 >> 16) & 0xffu; scales[7] = (utmp1 >> 24) & 0xffu;
    mins[0] = utmp2 & 0xffu; mins[1] = (utmp2 >> 8) & 0xffu;
    mins[2] = (utmp2 >> 16) & 0xffu; mins[3] = (utmp2 >> 24) & 0xffu;
    mins[4] = utmp3 & 0xffu; mins[5] = (utmp3 >> 8) & 0xffu;
    mins[6] = (utmp3 >> 16) & 0xffu; mins[7] = (utmp3 >> 24) & 0xffu;
    float d = half_bits_to_float(load_u16_le(wb)) * act_d[mi * n_blocks + b];
    float dmin = half_bits_to_float(load_u16_le(wb + 2)) * act_d[mi * n_blocks + b];
    for (uint g = 0; g < 8; ++g) {
      int isum = 0;
      int asum = 0;
      for (uint l = 0; l < 32; ++l) {
        int aq = s8_from_uchar(arow[b * 256u + g * 32u + l]);
        isum += aq * v[g * 32u + l];
        asum += aq;
      }
      sumf += d * float(int(scales[g]) * isum) - dmin * float(int(mins[g]) * asum);
    }
  }
  y[mi * n_rows + r] = sumf;
}

// params: [n, eps_bits, rows]. One thread per row; sequential f32
// accumulation (Metal has no double — see header note). Grid is padded
// to a threadgroup multiple, so out-of-range rows return immediately.
kernel void rmsnorm(const device float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    const device uint *params [[buffer(2)]],
                    const uint row [[thread_position_in_grid]]) {
  const uint n = params[0];
  if (row >= params[2]) return;
  float sum = 0.0f;
  const device float *xr = x + uint(row) * n;
  for (uint i = 0; i < n; ++i) sum += xr[i] * xr[i];
  float scale = 1.0f / sqrt(sum / float(n) + uint_bits_to_float(params[1]));
  device float *yr = y + uint(row) * n;
  for (uint i = 0; i < n; ++i) yr[i] = xr[i] * scale;
}

// params: [n, eps_bits, rows]. Fused RMSNorm + weight multiply:
// out = w[i] * (x[i] * scale), preserving beast-native op order.
kernel void rmsnorm_weighted(const device float *x [[buffer(0)]], const device float *w [[buffer(1)]],
                             device float *y [[buffer(2)]], const device uint *params [[buffer(3)]],
                             const uint row [[thread_position_in_grid]]) {
  const uint n = params[0];
  if (row >= params[2]) return;
  float sum = 0.0f;
  const device float *xr = x + uint(row) * n;
  for (uint i = 0; i < n; ++i) sum += xr[i] * xr[i];
  float scale = 1.0f / sqrt(sum / float(n) + uint_bits_to_float(params[1]));
  device float *yr = y + uint(row) * n;
  for (uint i = 0; i < n; ++i) yr[i] = w[i] * (xr[i] * scale);
}

// params: [len, limit_bits]
kernel void swiglu_clamp(const device float *gate [[buffer(0)]], const device float *up [[buffer(1)]],
                         device float *out [[buffer(2)]], const device uint *params [[buffer(3)]],
                         const uint i [[thread_position_in_grid]]) {
  if (i >= params[0]) return;
  float limit = uint_bits_to_float(params[1]);
  float g = min(gate[i], limit);
  float u = clamp(up[i], -limit, limit);
  out[i] = g / (1.0f + exp(-g)) * u;
}

// Residual layout: x[e + h*n_embd + t*hc*n_embd]; weights[h*nt + t];
// out[e + t*n_embd]. params: [n_embd, hc, nt]. One thread per (e, t),
// h=0 seeds the accumulator, then h ascending.
kernel void hc_pre(const device float *x [[buffer(0)]], const device float *weights [[buffer(1)]],
                   device float *out [[buffer(2)]], const device uint *params [[buffer(3)]],
                   const uint tid [[thread_position_in_grid]]) {
  const uint n_embd = params[0], hc = params[1], nt = params[2];
  if (tid >= n_embd * nt) return;
  const uint t = tid / n_embd;
  const uint e = tid % n_embd;
  const uint hc_dim = hc * n_embd;
  float acc = x[e + t * hc_dim] * weights[t];
  for (uint h = 1; h < hc; ++h) {
    acc += x[e + h * n_embd + t * hc_dim] * weights[h * nt + t];
  }
  out[e + t * n_embd] = acc;
}

// x: [n_embd, nt]; residual: [n_embd, hc, nt]; post: [hc, nt];
// comb: [(dst*hc + src)*nt + t]; out: [n_embd, hc, nt].
// params: [n_embd, hc, nt]. One thread per (dst, e, t); x*post seeds,
// then src ascending.
kernel void hc_post(const device float *x [[buffer(0)]], const device float *residual [[buffer(1)]],
                    const device float *post [[buffer(2)]], const device float *comb [[buffer(3)]],
                    device float *out [[buffer(4)]], const device uint *params [[buffer(5)]],
                    const uint tid [[thread_position_in_grid]]) {
  const uint n_embd = params[0], hc = params[1], nt = params[2];
  if (tid >= hc * n_embd * nt) return;
  const uint t = tid / (hc * n_embd);
  const uint rem = tid % (hc * n_embd);
  const uint dst = rem / n_embd;
  const uint e = rem % n_embd;
  const uint hc_dim = hc * n_embd;
  float cur = x[e + t * n_embd] * post[dst * nt + t];
  for (uint src = 0; src < hc; ++src) {
    cur += residual[e + src * n_embd + t * hc_dim] * comb[(dst * hc + src) * nt + t];
  }
  out[e + dst * n_embd + t * hc_dim] = cur;
}

static void insert_topk(thread float *vals, thread uint *ids, thread uint *count, uint k, float v,
                        uint idx) {
  if (*count < k) {
    uint pos = *count;
    while (pos > 0 && (vals[pos - 1] < v || (vals[pos - 1] == v && ids[pos - 1] > idx))) {
      vals[pos] = vals[pos - 1];
      ids[pos] = ids[pos - 1];
      --pos;
    }
    vals[pos] = v;
    ids[pos] = idx;
    *count += 1;
    return;
  }
  if (k == 0) return;
  uint last = *count - 1;
  if (v > vals[last] || (v == vals[last] && idx < ids[last])) {
    uint pos = last;
    while (pos > 0 && (vals[pos - 1] < v || (vals[pos - 1] == v && ids[pos - 1] > idx))) {
      vals[pos] = vals[pos - 1];
      ids[pos] = ids[pos - 1];
      --pos;
    }
    vals[pos] = v;
    ids[pos] = idx;
  }
}

// params: [n, k], k <= 16, one threadgroup of 128 threads. Each thread
// keeps its local top-k; the threadgroup merges in thread order through
// shared memory, then thread 0 writes the global top-k. Deterministic:
// values descending, ties by ascending index (beast-native topk order).
kernel void topk_sram(const device float *logits [[buffer(0)]], device uint *ids_out [[buffer(1)]],
                      device float *values_out [[buffer(2)]], const device uint *params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
  const uint lsize = 128; // host dispatches exactly 128 threads/threadgroup
  const uint n = params[0];
  const uint k = params[1];
  float local_v[16];
  uint local_i[16];
  uint local_c = 0;
  for (uint idx = lid; idx < n; idx += lsize) {
    insert_topk(local_v, local_i, &local_c, k, logits[idx], idx);
  }
  threadgroup float sh_v[128 * 16];
  threadgroup uint sh_i[128 * 16];
  threadgroup uint sh_c[128];
  for (uint j = 0; j < local_c; ++j) {
    sh_v[lid * 16 + j] = local_v[j];
    sh_i[lid * 16 + j] = local_i[j];
  }
  sh_c[lid] = local_c;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float gv[16];
    uint gi[16];
    uint gc = 0;
    for (uint t = 0; t < lsize; ++t) {
      for (uint j = 0; j < sh_c[t]; ++j) {
        insert_topk(gv, gi, &gc, k, sh_v[t * 16 + j], sh_i[t * 16 + j]);
      }
    }
    for (uint j = 0; j < gc; ++j) {
      ids_out[j] = gi[j];
      values_out[j] = gv[j];
    }
  }
}

// params: [n]. One threadgroup of 128 threads; fixed-order reduction.
kernel void logits_minmax(const device float *logits [[buffer(0)]], device float *out_min [[buffer(1)]],
                          device float *out_max [[buffer(2)]], const device uint *params [[buffer(3)]],
                          uint lid [[thread_position_in_threadgroup]]) {
  const uint lsize = 128; // host dispatches exactly 128 threads/threadgroup
  const uint n = params[0];
  float lo = INFINITY;
  float hi = -INFINITY;
  for (uint idx = lid; idx < n; idx += lsize) {
    lo = min(lo, logits[idx]);
    hi = max(hi, logits[idx]);
  }
  threadgroup float sh_lo[128];
  threadgroup float sh_hi[128];
  sh_lo[lid] = lo;
  sh_hi[lid] = hi;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float rlo = INFINITY;
    float rhi = -INFINITY;
    for (uint t = 0; t < lsize; ++t) {
      rlo = min(rlo, sh_lo[t]);
      rhi = max(rhi, sh_hi[t]);
    }
    out_min[0] = rlo;
    out_max[0] = rhi;
  }
}

// params: [n, lo_bits, hi_bits]. One threadgroup of 64 threads; each
// thread accumulates a local 64-bin histogram, then thread 0 merges in
// thread order. Bin rule matches ops::histogram_64 exactly.
kernel void histogram_64(const device float *values [[buffer(0)]], device uint *counts [[buffer(1)]],
                         const device uint *params [[buffer(2)]],
                         uint lid [[thread_position_in_threadgroup]]) {
  const uint lsize = 64; // host dispatches exactly 64 threads/threadgroup
  const uint n = params[0];
  float lo = uint_bits_to_float(params[1]);
  float hi = uint_bits_to_float(params[2]);
  uint local[64];
  for (uint b = 0; b < 64; ++b) local[b] = 0;
  for (uint idx = lid; idx < n; idx += lsize) {
    uint bin = 0;
    if (hi != lo) {
      bin = uint((values[idx] - lo) / (hi - lo) * 64.0f);
      if (bin >= 64) bin = 63;
    }
    local[bin] += 1;
  }
  threadgroup uint sh[64 * 64];
  for (uint b = 0; b < 64; ++b) sh[lid * 64 + b] = local[b];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    for (uint b = 0; b < 64; ++b) {
      uint total = 0;
      for (uint t = 0; t < lsize; ++t) total += sh[t * 64 + b];
      counts[b] = total;
    }
  }
}

// params: [n_rows, row_len, offset, n_dims, invert]. One thread per
// (row, pair); rotates consecutive pairs (offset+2j, offset+2j+1) by the
// interleaved cos/sin cache. `invert` applies ROPE_BACK (sin negated).
// Plain regime only (see src/rope.rs).
kernel void rope(device float *row [[buffer(0)]], const device float *cache [[buffer(1)]],
                 const device uint *params [[buffer(2)]],
                 const uint tid [[thread_position_in_grid]]) {
  const uint n_pairs = params[3] / 2;
  if (tid >= params[0] * n_pairs) return;
  const uint r = tid / n_pairs;
  const uint j = tid % n_pairs;
  const uint i0 = params[2] + 2 * j;
  const float c = cache[2 * j];
  float s = cache[2 * j + 1];
  if (params[4] != 0) s = -s;
  const float x0 = row[r * params[1] + i0];
  const float x1 = row[r * params[1] + i0 + 1];
  row[r * params[1] + i0] = x0 * c - x1 * s;
  row[r * params[1] + i0 + 1] = x0 * s + x1 * c;
}

// params: [pos, head_dim]. Copies one kv row from src into kv[pos].
kernel void kv_append(const device float *src [[buffer(0)]], device float *kv [[buffer(1)]],
                      const device uint *params [[buffer(2)]],
                      const uint d [[thread_position_in_grid]]) {
  if (d >= params[1]) return;
  kv[params[0] * params[1] + d] = src[d];
}

// params: [n_head, head_dim, n_keys, n_swa, kq_scale_bits]. One thread per
// head; K == V (MLA window row). Softmax mirrors ops::softmax_row_sinks
// exactly: wp = x*scale + mask (masked u: -inf), M = max(max wp, sink),
// p = exp(wp-M) / (sum + exp(sink-M)), accumulate u ascending.
// Mask: u > pos is impossible (n_keys == pos+1); mask iff (pos-u) >= n_swa.
kernel void attn_decode(const device float *q [[buffer(0)]], const device float *kv [[buffer(1)]],
                        const device float *sinks [[buffer(2)]], device float *out [[buffer(3)]],
                        const device uint *params [[buffer(4)]],
                        const uint h [[thread_position_in_grid]]) {
  const uint n_head = params[0];
  const uint hd = params[1];
  const uint n_keys = params[2];
  const uint n_swa = params[3];
  const float scale = uint_bits_to_float(params[4]);
  if (h >= n_head) return;
  const uint pos = n_keys - 1;
  float scores[1024];
  if (n_keys > 1024) return; // host caps max_seq; decode uses n_keys <= max_seq
  for (uint u = 0; u < n_keys; ++u) {
    float d = 0.0f;
    for (uint a = 0; a < hd; ++a) d += kv[u * hd + a] * q[h * hd + a];
    float wp = d * scale;
    if (pos - u >= n_swa) wp = -INFINITY;
    scores[u] = wp;
  }
  float m = scores[0];
  for (uint u = 1; u < n_keys; ++u) m = max(m, scores[u]);
  const float sink = sinks[h];
  m = max(m, sink);
  float sum = 0.0f;
  for (uint u = 0; u < n_keys; ++u) {
    scores[u] = exp(scores[u] - m);
    sum += scores[u];
  }
  sum += exp(sink - m);
  const float inv = 1.0f / sum;
  for (uint d = 0; d < hd; ++d) out[h * hd + d] = 0.0f;
  for (uint u = 0; u < n_keys; ++u) {
    const float p = scores[u] * inv;
    for (uint d = 0; d < hd; ++d) out[h * hd + d] += p * kv[u * hd + d];
  }
}
