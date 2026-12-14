// Independent CUDA Graph controls. One issued operation per lane and iteration.
// Build with nvcc -O3 -arch=sm_100a -std=c++17 auxiliary.cu -o moe_auxiliary
#include <cuda_runtime.h>
#include <cstdio>
#include <initializer_list>
#include <cstdlib>
#include <cstdint>

#define CUDA(x) do { cudaError_t rc = (x); if (rc != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(rc)); exit(1); } } while (0)

enum Op { Empty, Fma, Exp2, WarpMax, Convert, Atomic, Gather };
constexpr int Threads = 256;
constexpr int Size = 1 << 26;

template<Op op>
__global__ void service(float *dst, const float *src, unsigned *counts, int steps, int stride) {
    if constexpr (op == Empty) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float x = src[idx];
    #pragma unroll 4
    for (int i = 0; i < steps; ++i) {
        if constexpr (op == Fma) x = __fmaf_rn(x, 0.99999f, 0.00001f);
        if constexpr (op == Exp2) asm volatile("ex2.approx.f32 %0, %1;" : "=f"(x) : "f"(-x));
        if constexpr (op == WarpMax) {
            int v;
            asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(v) : "r"(__float_as_int(x)));
            x = __int_as_float(v);
        }
        if constexpr (op == Convert) {
            // packed e4m3 conversion, two scalar values per lane
            unsigned short pair;
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(pair) : "f"(x));
            x = __uint_as_float(0x3f000000u | static_cast<unsigned>(pair));
        }
        if constexpr (op == Atomic)
            atomicAdd(counts + blockIdx.x * Threads + threadIdx.x % stride, 1u);
        if constexpr (op == Gather) {
            int offset = ((idx + i * blockDim.x * gridDim.x) * stride) & (Size - 1);
            x += reinterpret_cast<const volatile float *>(src)[offset];
        }
    }
    dst[idx] = x;
}

template<Op op>
void measure(const char *kind, int blocks, int steps, int stride, cudaStream_t s,
             float *out, float *in, unsigned *counters) {
    constexpr int repeat = 8;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t a, b;
    CUDA(cudaEventCreate(&a));
    CUDA(cudaEventCreate(&b));
    CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < repeat; ++i)
        service<op><<<blocks, Threads, 0, s>>>(out, in, counters, steps, stride);
    CUDA(cudaStreamEndCapture(s, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int j = 0; j < 3; ++j) CUDA(cudaGraphLaunch(exec, s));
    printf("{\"op\":\"%s\",\"blocks\":%d,\"steps\":%d,\"stride\":%d,\"samples_us\":[",
        kind, blocks, steps, stride);
    for (int j = 0; j < 17; ++j) {
        CUDA(cudaEventRecord(a, s));
        CUDA(cudaGraphLaunch(exec, s));
        CUDA(cudaEventRecord(b, s));
        CUDA(cudaEventSynchronize(b));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, a, b));
        printf("%s%.8g", j ? "," : "", ms * 1000 / repeat);
    }
    puts("]}");
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaEventDestroy(a));
    CUDA(cudaEventDestroy(b));
}

int main() {
    cudaDeviceProp dev;
    CUDA(cudaGetDeviceProperties(&dev, 0));
    if (dev.major != 10 || dev.minor != 0 || dev.multiProcessorCount != 148) return 2;
    fprintf(stderr, "%s %d SM\n", dev.name, dev.multiProcessorCount);
    cudaStream_t s;
    CUDA(cudaStreamCreate(&s));
    float *in, *out;
    unsigned *counts;
    CUDA(cudaMalloc(&in, Size * sizeof(float)));
    CUDA(cudaMalloc(&out, Size * sizeof(float)));
    CUDA(cudaMalloc(&counts, Size * sizeof(unsigned)));
    CUDA(cudaMemset(in, 0x3e, Size * sizeof(float)));
    CUDA(cudaMemset(counts, 0, Size * sizeof(unsigned)));
    CUDA(cudaDeviceSynchronize());
    measure<Empty>("launch", 1, 1, 1, s, out, in, counts);
    for (int blocks : {148, 1184, 4736}) {
        for (int steps : {32, 128, 512}) {
            measure<Fma>("fma", blocks, steps, 1, s, out, in, counts);
            measure<Exp2>("exp2", blocks, steps, 1, s, out, in, counts);
            measure<Convert>("convert", blocks, steps, 1, s, out, in, counts);
            measure<WarpMax>("reduce", blocks, steps, 1, s, out, in, counts);
        }
        for (int steps : {4, 16, 64}) {
            for (int stride : {256, 8, 1})
                measure<Atomic>("atomic", blocks, steps, stride, s, out, in, counts);
            for (int stride : {1, 4, 8})
                measure<Gather>("gather", blocks, steps, stride, s, out, in, counts);
        }
    }
    CUDA(cudaStreamDestroy(s));
    CUDA(cudaFree(counts));
    CUDA(cudaFree(in));
    CUDA(cudaFree(out));
}
