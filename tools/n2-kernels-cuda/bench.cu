/* beast-native N2-2 Step 1 GATE G-1b — in-VRAM bandwidth of the sm_75 dense
 * quant-GEMV kernels vs the measured 431 GB/s device-read ceiling.
 *
 * Protocol (owner + inference-optimisation skill): device-resident weights
 * (no per-call upload in the timed path), INTERLEAVED control -> candidate ->
 * control per trial, >= 6 medians (9 trials, cold trial 1 dropped), nonzero
 * checksums (prove the reads/GEMVs are real), nvidia-smi co-tenant state per
 * run. Control = grid-stride uint4 read of the SAME weight buffer (the
 * cuda_bench 431 GB/s pattern). Candidate = bn_cuda_gemv_dev streaming the
 * weights. Effective GB/s = weight_bytes / candidate_time.
 *
 * L2 FLUSH (owner requirement, this revision): every timed kernel is
 * preceded by a 64 MiB cudaMemsetAsync (>> the 4 MiB L2) on the same
 * stream, so neither control nor candidate benefits from the other's
 * residue — all reported GB/s are L2-FLUSHED (DRAM-bound).
 *
 * Shapes: ALL FIVE dense formats carry a >= 64 MiB gated (DRAM-bound)
 * shape (Q6_K output-head, Q8_0 [16384x5120], Q5_K [20480x5120], BF16
 * [8192x5120], F32 [4096x5120]); the smaller historical shapes are kept
 * for reference (reported, not gated).
 *
 * Gate: candidate >= 320 GB/s (75% of 431) on the LARGE memory-bound shapes.
 * Small/latency-bound shapes are reported but not gated. Honest flag on any
 * miss (Step 2 G-a / Step 3 G-3b discipline) + memory-bound vs latency-bound
 * distinction.
 *
 * Build: nvcc 13.5 -arch=sm_75 -Xptxas -v (see build.cmd). Read-only w.r.t.
 * the model; synthetic weights only. Copyright (c) the beast-runtime
 * authors; MIT.
 */
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#include "bn_cuda.h"

#define CUDA_OK(call)                                                                  \
    do {                                                                               \
        cudaError_t e = (call);                                                        \
        if (e != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error %s @ %d: %s\n", #call, __LINE__,          \
                         cudaGetErrorString(e));                                       \
            std::exit(2);                                                              \
        }                                                                              \
    } while (0)

/* ---- control: grid-stride uint4 read of the weight buffer (max bandwidth) */
__global__ void k_read_ctrl(const uint4 *buf, size_t n_u4, unsigned long long *out) {
    unsigned long long sum = 0;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n_u4; i += stride) {
        uint4 v = buf[i];
        sum += (unsigned long long)v.x + v.y + v.z + v.w;
    }
    /* warp reduce + one atomic per warp */
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, sum);
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n ? (n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2])) : 0.0;
}

struct Shape {
    const char *name;
    int fmt;
    size_t n_out, n_in;
    size_t row_bytes;
};

int main(int argc, char **argv) {
    int trials = (argc > 1) ? std::atoi(argv[1]) : 9;
    if (trials < 7) trials = 7;
    const char *outpath = (argc > 2) ? argv[2] : nullptr;
    /* kernel mode: 0 = FAST (default, G1v2 shipping pack), 1 = EXACT
     * (the --bit-exact debug pack). */
    int mode = (argc > 3) ? std::atoi(argv[3]) : BN_CUDA_MODE_FAST;
    FILE *out = outpath ? std::fopen(outpath, "w") : stdout;
    if (!out) { std::perror("fopen"); return 2; }

    if (!bn_cuda_have_device()) {
        std::fprintf(out, "G-1b SKIP: no sm_75 device / CUDA lib (%s)\n", bn_cuda_last_error());
        std::fclose(out);
        return 0;
    }
    std::fprintf(out, "io_lib_g1b: %s | trials=%d (median of %d, cold dropped) | L2-FLUSHED (64 MiB memset before every timed kernel) | mode=%s\n",
                 bn_cuda_version(), trials, trials - 1,
                 mode == BN_CUDA_MODE_EXACT ? "EXACT (bit-exact debug)" : "FAST (default, G1v2)");
    std::fprintf(out, "anchor: N2-0 device-read 431 GB/s; gate >= 320 GB/s (75%%)\n\n");

    /* All five dense formats: >= 64 MiB gated shapes + historical smalls.
     * row_bytes per fmt. */
    std::vector<Shape> shapes = {
        {"Q6_K output-head [129280x5120]", BN_CUDA_FMT_Q6_K, 129280, 5120, (5120 / 256) * 210},
        {"Q8_0 [16384x5120] (gated)",      BN_CUDA_FMT_Q8_0, 16384,  5120, (5120 / 32) * 34},
        {"Q8_0 attn_output_b [8192x5120]", BN_CUDA_FMT_Q8_0, 8192,   5120, (5120 / 32) * 34},
        {"Q6_K [5120x5120]",               BN_CUDA_FMT_Q6_K, 5120,   5120, (5120 / 256) * 210},
        {"Q5_K [20480x5120] (gated)",      BN_CUDA_FMT_Q5_K, 20480,  5120, (5120 / 256) * 176},
        {"Q5_K shexp [5120x2304]",         BN_CUDA_FMT_Q5_K, 5120,   2304, (2304 / 256) * 176},
        {"BF16 [8192x5120] (gated)",       BN_CUDA_FMT_BF16, 8192,   5120, 5120 * 2},
        {"F32 [4096x5120] (gated)",        BN_CUDA_FMT_F32,  4096,   5120, 5120 * 4},
        {"F32 router [384x5120] (small)",  BN_CUDA_FMT_F32,  384,    5120, 5120 * 4},
    };

    uint64_t seed = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return (seed >> 33) & 0xff;
    };

    /* L2 flush buffer: 64 MiB >> 4 MiB L2 (RTX 2070). Stream-ordered
     * memsetAsync before each timed kernel => cold-L2 measurements. */
    const size_t FLUSH_BYTES = (size_t)64 << 20;
    uint8_t *dev_flush = nullptr;
    CUDA_OK(cudaMalloc(&dev_flush, FLUSH_BYTES));

    for (const Shape &s : shapes) {
        size_t w_bytes = s.n_out * s.row_bytes;
        size_t n_blk = (s.fmt == BN_CUDA_FMT_Q8_0) ? s.n_in / 32
                        : (s.fmt == BN_CUDA_FMT_Q5_K || s.fmt == BN_CUDA_FMT_Q6_K) ? s.n_in / 256
                        : 0;
        size_t act_bytes = (s.fmt == BN_CUDA_FMT_F32 || s.fmt == BN_CUDA_FMT_BF16)
                               ? s.n_in * 4
                               : (s.fmt == BN_CUDA_FMT_Q8_0) ? n_blk * 34 : n_blk * 292;

        uint8_t *dev_w = nullptr;
        CUDA_OK(cudaMalloc(&dev_w, w_bytes));
        std::vector<uint8_t> hw(w_bytes);
        if (s.fmt == BN_CUDA_FMT_F32 || s.fmt == BN_CUDA_FMT_BF16) {
            /* Finite random weights: random bytes could decode to NaN/Inf.
             * F32: raw finite f32 LE; BF16: RNE-rounded bf16 bits of the
             * same finite f32 (matches f32_to_bf16_bits for finite inputs). */
            uint64_t fs = 0x123456789ABCDEFull;
            auto frnd = [&]() {
                fs = fs * 6364136223846793005ull + 1442695040888963407ull;
                return (float)((int)((fs >> 33) & 0xffff) - 32768) / 32768.0f;
            };
            size_t o = 0;
            for (size_t i = 0; i < s.n_out; ++i) {
                for (size_t j = 0; j < s.n_in; ++j) {
                    float v = frnd();
                    uint32_t u;
                    std::memcpy(&u, &v, 4);
                    if (s.fmt == BN_CUDA_FMT_F32) {
                        std::memcpy(&hw[o], &u, 4);
                        o += 4;
                    } else {
                        uint32_t b = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
                        uint16_t bb = (uint16_t)b;
                        std::memcpy(&hw[o], &bb, 2);
                        o += 2;
                    }
                }
            }
        } else {
            /* fill host weights: random bytes; bound fp16 scale fields so the
             * GEMV output is finite (nonzero checksum) — bandwidth is
             * read-bound anyway */
            for (size_t i = 0; i < w_bytes; ++i) hw[i] = (uint8_t)rnd();
        }
        auto bound = [&](size_t stride, size_t d_off, size_t dmin_off) {
            uint16_t d = 0x3800;      /* fp16 ~0.5 */
            uint16_t dm = 0x3000;     /* fp16 ~0.25 */
            for (size_t b = 0; b < w_bytes; b += stride) {
                if (b + d_off + 2 <= w_bytes) std::memcpy(&hw[b + d_off], &d, 2);
                if (dmin_off && b + dmin_off + 2 <= w_bytes) std::memcpy(&hw[b + dmin_off], &dm, 2);
            }
        };
        if (s.fmt == BN_CUDA_FMT_Q8_0) bound(34, 0, 0);
        else if (s.fmt == BN_CUDA_FMT_Q5_K) bound(176, 0, 2);
        else if (s.fmt == BN_CUDA_FMT_Q6_K) bound(210, 208, 0);
        CUDA_OK(cudaMemcpy(dev_w, hw.data(), w_bytes, cudaMemcpyHostToDevice));

        /* activations (device, pre-quantized) */
        std::vector<float> hx(s.n_in);
        for (size_t i = 0; i < s.n_in; ++i) hx[i] = (float)((int)(rnd() % 2000) - 1000) / 500.0f;
        void *dev_act = nullptr;
        CUDA_OK(cudaMalloc(&dev_act, act_bytes));
        /* quantize host activations -> device dev_act (the lib does the
         * host->device copy + per-format quantization; no separate memcpy —
         * act_bytes < n_in*4 for the quantized formats) */
        if (bn_cuda_quant_act(s.fmt, hx.data(), dev_act, s.n_in, nullptr) != 0) {
            std::fprintf(stderr, "quant_act failed: %s\n", bn_cuda_last_error());
            return 3;
        }

        float *dev_y = nullptr;
        CUDA_OK(cudaMalloc(&dev_y, s.n_out * 4));

        size_t n_u4 = w_bytes / 16;
        unsigned long long *dev_sum = nullptr;
        CUDA_OK(cudaMalloc(&dev_sum, 8));

        cudaEvent_t ev0, ev1;
        CUDA_OK(cudaEventCreate(&ev0));
        CUDA_OK(cudaEventCreate(&ev1));

        std::vector<double> ctrl_gbs, cand_gbs;
        unsigned long long ctrl_ck = 0, y_ck = 0;
        const int CTRL_GRID = 1024, CTRL_BLOCK = 256;

        for (int t = 0; t < trials; ++t) {
            /* --- control: L2-flushed read of the weight buffer --- */
            CUDA_OK(cudaMemsetAsync(dev_flush, 0, FLUSH_BYTES));
            CUDA_OK(cudaEventRecord(ev0));
            k_read_ctrl<<<CTRL_GRID, CTRL_BLOCK>>>((const uint4 *)dev_w, n_u4, dev_sum);
            CUDA_OK(cudaEventRecord(ev1));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms_ctrl = 0;
            CUDA_OK(cudaEventElapsedTime(&ms_ctrl, ev0, ev1));
            CUDA_OK(cudaMemcpy(&ctrl_ck, dev_sum, 8, cudaMemcpyDeviceToHost));

            /* --- candidate: L2-flushed GEMV streaming the weights --- */
            CUDA_OK(cudaMemsetAsync(dev_flush, 0, FLUSH_BYTES));
            CUDA_OK(cudaEventRecord(ev0));
            int rc = bn_cuda_gemv_dev(s.fmt, dev_w, dev_act, dev_y, s.n_out, s.n_in, mode, nullptr);
            if (rc != 0) { std::fprintf(stderr, "gemv_dev failed: %s\n", bn_cuda_last_error()); return 3; }
            CUDA_OK(cudaEventRecord(ev1));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms_cand = 0;
            CUDA_OK(cudaEventElapsedTime(&ms_cand, ev0, ev1));

            if (t == 0) {
                /* cold trial: checksum only, excluded from medians */
                std::vector<float> hy(s.n_out);
                CUDA_OK(cudaMemcpy(hy.data(), dev_y, s.n_out * 4, cudaMemcpyDeviceToHost));
                for (float v : hy) if (v != 0.0f) y_ck = 1;
            } else {
                double cg = (ms_ctrl > 0) ? (double)w_bytes / (ms_ctrl * 1e-3) / 1e9 : 0;
                double gg = (ms_cand > 0) ? (double)w_bytes / (ms_cand * 1e-3) / 1e9 : 0;
                ctrl_gbs.push_back(cg);
                cand_gbs.push_back(gg);
            }
        }

        double mctrl = median(ctrl_gbs), mcand = median(cand_gbs);
        double mn = cand_gbs.empty() ? 0 : *std::min_element(cand_gbs.begin(), cand_gbs.end());
        double mx = cand_gbs.empty() ? 0 : *std::max_element(cand_gbs.begin(), cand_gbs.end());
        bool gated = (s.row_bytes * s.n_out) >= (64u << 20); /* >= 64 MiB = memory-bound target */
        std::fprintf(out,
            "%-34s w=%.1f MiB  ctrl=%.1f GB/s  CAND=%.1f GB/s [%.1f..%.1f]  %s\n",
            s.name, (double)w_bytes / (1024 * 1024), mctrl, mcand, mn, mx,
            gated ? (mcand >= 320.0 ? "GATE PASS (>=320)" : "GATE MISS (<320)")
                  : "(small/latency-bound, not gated)");
        std::fprintf(out, "    checksums: ctrl_sum=%llu (nonzero=%d)  y_nonzero=%d  n=%zu\n",
                     ctrl_ck, (int)(ctrl_ck != 0), (int)y_ck, cand_gbs.size());

        CUDA_OK(cudaFree(dev_w));
        CUDA_OK(cudaFree(dev_act));
        CUDA_OK(cudaFree(dev_y));
        CUDA_OK(cudaFree(dev_sum));
        CUDA_OK(cudaEventDestroy(ev0));
        CUDA_OK(cudaEventDestroy(ev1));
    }

    CUDA_OK(cudaFree(dev_flush));
    std::fflush(out);
    if (outpath) std::fclose(out);
    return 0;
}