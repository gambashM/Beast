/* cuda_bench.cu - RTX 2070 (sm_75) bandwidth + FP16-TC GEMM + pinned H2D (N2-0).
 *
 * Build: nvcc 13.5, -arch=sm_75, link cuBLAS (see build.ps1).
 * Benchmarks (each: 9 trials, FIRST cold trial discarded from stats):
 *  1) D2D memcpy of a 1 GiB device buffer. Convention: copy GB/s = bytes/time;
 *     effective traffic = 2 * bytes / time (read src + write dst).
 *  2) Pure device read: grid-stride float4 reduction kernel over the same
 *     1 GiB buffer, per-block partials written out (no atomics). Read GB/s =
 *     bytes/time.
 *  3) FP16 Tensor Core GEMM 4096x4096x4096, A/B = CUDA_R_16F,
 *     computeType = CUBLAS_COMPUTE_32F, C = CUDA_R_32F, via cublasGemmEx.
 *     TFLOPS = 2 * 4096^3 / time. Prints cuBLAS version + device props to
 *     prove it ran on the 2070.
 *  4) Pinned Host->Device DMA: 256 MiB cudaMallocHost buffer, cudaMemcpyAsync.
 *     GB/s = bytes / 1e9 / seconds (decimal GB).
 *
 * ASCII only. Usage: cuda_bench.exe [trials] [output_path]
 */
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cmath>

#define DEV_BUF ((size_t)1024 * 1024 * 1024) /* 1 GiB */
#define H2D_BUF ((size_t)256 * 1024 * 1024)  /* 256 MiB */
#define GEMM_N  4096

static FILE *g_f = NULL;

static void log_both(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stdout, fmt, ap);
    va_end(ap);
    if (g_f) { va_start(ap, fmt); vfprintf(g_f, fmt, ap); va_end(ap); }
    fflush(stdout);
}

static void cuda_check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { fprintf(stderr, "FATAL: %s: %s\n", what, cudaGetErrorString(e)); exit(2); }
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static void print_stats(const char *label, double *v, int n, const char *unit) {
    double s[64];
    int used = n - 1; /* drop cold trial 0 */
    if (used > 64) used = 64;
    for (int i = 0; i < used; i++) s[i] = v[i + 1];
    qsort(s, used, sizeof(double), cmp_dbl);
    double med = (used % 2) ? s[used / 2] : 0.5 * (s[used / 2 - 1] + s[used / 2]);
    log_both("SUMMARY %-16s trials=%d used=%d median=%.3f %s min=%.3f max=%.3f\n",
             label, n, used, med, unit, s[0], s[used - 1]);
}

__global__ void fill_half(__half *p, size_t n, __half v) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) p[i] = v;
}

__global__ void read_reduce(const float4 *__restrict__ buf, size_t n4, float *partial) {
    float s = 0.0f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = buf[i];
        s += v.x + v.y + v.z + v.w;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = sh[0];
}

int main(int argc, char **argv) {
    int trials = 9;
    if (argc > 1) trials = atoi(argv[1]);
    if (argc > 2) { g_f = fopen(argv[2], "w"); if (!g_f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 2; } }
    if (trials < 2) { fprintf(stderr, "need >=2 trials (first is cold, discarded)\n"); return 2; }

    /* ---- device properties ---- */
    cudaDeviceProp prop;
    cuda_check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    log_both("== cuda_bench device ==\n");
    log_both("name=%s cc=%d.%d SMs=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    int clockRateKhz = 0, memClockKhz = 0;
    cuda_check(cudaDeviceGetAttribute(&clockRateKhz, cudaDevAttrClockRate, 0), "attr clockRate");
    cuda_check(cudaDeviceGetAttribute(&memClockKhz, cudaDevAttrMemoryClockRate, 0), "attr memClockRate");
    log_both("totalGlobalMem=%.2f GiB L2=%.1f MiB clockRate=%.0f MHz memClock=%.0f MHz memBusWidth=%d-bit\n",
             (double)prop.totalGlobalMem / (1073741824.0),
             (double)prop.l2CacheSize / 1048576.0,
             (double)clockRateKhz / 1000.0, (double)memClockKhz / 1000.0,
             prop.memoryBusWidth);
    /* GDDR6: data rate = 2 x memory clock; BW = rate * busWidth / 8 (bytes/s) */
    log_both("pciBusID=%d.%d.%d theoretical mem BW = 2 * %.0f MHz * %d bit / 8 = %.1f GB/s\n",
             prop.pciBusID, prop.pciDeviceID, prop.pciDomainID,
             (double)memClockKhz / 1000.0, prop.memoryBusWidth,
             2.0 * ((double)memClockKhz / 1000.0) * prop.memoryBusWidth / 8.0 / 1000.0);

    /* ---- allocate ---- */
    unsigned char *dSrc = NULL, *dDst = NULL;
    cuda_check(cudaMalloc((void **)&dSrc, DEV_BUF), "cudaMalloc src");
    cuda_check(cudaMalloc((void **)&dDst, DEV_BUF), "cudaMalloc dst");
    cuda_check(cudaMemset(dSrc, 0x3C, DEV_BUF), "memset src");
    cuda_check(cudaMemset(dDst, 0, DEV_BUF), "memset dst");
    float *dPartial = NULL;
    cuda_check(cudaMalloc((void **)&dPartial, 4096 * sizeof(float)), "cudaMalloc partial");

    __half *dA = NULL, *dB = NULL;
    float *dC = NULL;
    size_t gemmBytes = (size_t)GEMM_N * GEMM_N;
    cuda_check(cudaMalloc((void **)&dA, gemmBytes * sizeof(__half)), "cudaMalloc A");
    cuda_check(cudaMalloc((void **)&dB, gemmBytes * sizeof(__half)), "cudaMalloc B");
    cuda_check(cudaMalloc((void **)&dC, gemmBytes * sizeof(float)), "cudaMalloc C");
    fill_half<<<256, 256>>>(dA, gemmBytes, __float2half(0.5f));
    fill_half<<<256, 256>>>(dB, gemmBytes, __float2half(0.25f));
    cuda_check(cudaMemset(dC, 0, gemmBytes * sizeof(float)), "memset C");
    cuda_check(cudaDeviceSynchronize(), "init sync");

    void *hPinned = NULL;
    cuda_check(cudaMallocHost(&hPinned, H2D_BUF), "cudaMallocHost");
    memset(hPinned, 0x5A, H2D_BUF);

    cudaEvent_t e0, e1;
    cuda_check(cudaEventCreate(&e0), "eventCreate e0");
    cuda_check(cudaEventCreate(&e1), "eventCreate e1");

    /* ---- cuBLAS ---- */
    cublasHandle_t hb;
    cublasStatus_t st = cublasCreate(&hb);
    if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "FATAL: cublasCreate %d\n", (int)st); return 2; }
    int cublasVer = 0;
    cublasGetVersion(hb, &cublasVer);
    log_both("cuBLAS version=%d (major*100+minor)\n", cublasVer);

    double d2d[64], red[64], gemm[64], h2d[64];
    float hostSum = 0.0f;

    for (int tr = 0; tr < trials; tr++) {
        /* D2D copy */
        cuda_check(cudaEventRecord(e0, 0), "rec d2d0");
        cuda_check(cudaMemcpyAsync(dDst, dSrc, DEV_BUF, cudaMemcpyDeviceToDevice, 0), "memcpy D2D");
        cuda_check(cudaEventRecord(e1, 0), "rec d2d1");
        cuda_check(cudaEventSynchronize(e1), "sync d2d");
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        d2d[tr] = (double)DEV_BUF / 1e9 / (ms / 1e3);
        log_both("TRIAL d2d   %d %8.3f ms %8.2f GB/s (effective %.2f GB/s r+w)\n",
                 tr + 1, ms, d2d[tr], 2.0 * d2d[tr]);

        /* device read reduction */
        cuda_check(cudaEventRecord(e0, 0), "rec red0");
        read_reduce<<<512, 256>>>((const float4 *)dSrc, DEV_BUF / sizeof(float4), dPartial);
        cuda_check(cudaEventRecord(e1, 0), "rec red1");
        cuda_check(cudaEventSynchronize(e1), "sync red");
        cudaEventElapsedTime(&ms, e0, e1);
        red[tr] = (double)DEV_BUF / 1e9 / (ms / 1e3);
        log_both("TRIAL read  %d %8.3f ms %8.2f GB/s\n", tr + 1, ms, red[tr]);

        /* FP16 TC GEMM 4096^3, FP32 accumulate */
        float alpha = 1.0f, beta = 0.0f;
        cuda_check(cudaEventRecord(e0, 0), "rec gemm0");
        st = cublasGemmEx(hb, CUBLAS_OP_N, CUBLAS_OP_N, GEMM_N, GEMM_N, GEMM_N,
                          &alpha, dA, CUDA_R_16F, GEMM_N,
                          dB, CUDA_R_16F, GEMM_N,
                          &beta, dC, CUDA_R_32F, GEMM_N,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cuda_check(cudaEventRecord(e1, 0), "rec gemm1");
        cuda_check(cudaEventSynchronize(e1), "sync gemm");
        if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "FATAL: cublasGemmEx %d\n", (int)st); return 2; }
        cudaEventElapsedTime(&ms, e0, e1);
        gemm[tr] = 2.0 * (double)GEMM_N * GEMM_N * GEMM_N / 1e12 / (ms / 1e3);
        log_both("TRIAL gemm  %d %8.3f ms %8.3f TFLOPS\n", tr + 1, ms, gemm[tr]);

        /* pinned H2D */
        cuda_check(cudaEventRecord(e0, 0), "rec h2d0");
        cuda_check(cudaMemcpyAsync(dDst, hPinned, H2D_BUF, cudaMemcpyHostToDevice, 0), "memcpy H2D");
        cuda_check(cudaEventRecord(e1, 0), "rec h2d1");
        cuda_check(cudaEventSynchronize(e1), "sync h2d");
        cudaEventElapsedTime(&ms, e0, e1);
        h2d[tr] = (double)H2D_BUF / 1e9 / (ms / 1e3);
        log_both("TRIAL h2d   %d %8.3f ms %8.2f GB/s\n", tr + 1, ms, h2d[tr]);
    }

    /* checksum: reduction kernel really read the buffer */
    float *hPartial = (float *)malloc(512 * sizeof(float));
    cuda_check(cudaMemcpy(hPartial, dPartial, 512 * sizeof(float), cudaMemcpyDeviceToHost), "cpy partial");
    for (int i = 0; i < 512; i++) hostSum += hPartial[i];
    log_both("reduction checksum=%.4e (nonzero => reads were real)\n", (double)hostSum);
    free(hPartial);

    print_stats("gpu-d2d", d2d, trials, "GB/s");
    print_stats("gpu-read", red, trials, "GB/s");
    print_stats("gpu-gemm-fp16tc", gemm, trials, "TFLOPS");
    print_stats("gpu-h2d-pinned", h2d, trials, "GB/s");

    cublasDestroy(hb);
    cudaFree(dSrc); cudaFree(dDst); cudaFree(dPartial);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaFreeHost(hPinned);
    if (g_f) fclose(g_f);
    return 0;
}