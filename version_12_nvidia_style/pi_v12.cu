// This kernel is a faithful single-file port of the NVIDIA CUDA Samples
// "MC_EstimatePiInlineP" (Samples/2_Concepts_and_Techniques) compiled
// apples-to-apples with the same nvcc flags (-O3 --use_fast_math -lcurand)
// as every other version in this project. The NVIDIA original spans three
// files (main.cpp / piestimator.cu / test.cpp) and is designed as a clean
// concept demonstration, not a tuned workload. Key structural choices that
// are intentionally preserved here (and differ from v7+):
//   • curandState (XORWOW, 48 B/thread) allocated in global memory
//   • Two kernel launches: initRNG writes state, computeValue reads it back
//   • Shared-memory tree reduction (not warp shuffle)
//   • Grid sized to ~10–20 blocks per SM (conservative, as in the original)
// This lets us put a precise number on the overhead those choices carry.

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>
#include <climits>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d — %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

typedef unsigned long long Count;

const int seq_iter = 100000;   // iterations per thread — same as all other versions

// ── Kernel 1: initialise one curandState per thread in global memory ────────
__global__ void initRNG(curandState *rngStates, unsigned int seed) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curand_init(seed, tid, 0, &rngStates[tid]);
}

// ── Kernel 2: sample + shared-memory tree reduction (NVIDIA original style) ─
__global__ void computeValue(Count *results,
                             curandState *rngStates,
                             int numIter) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load RNG state from global memory (48-byte read per thread)
    curandState localState = rngStates[tid];

    unsigned int pointsInside = 0;
    for (int i = 0; i < numIter; i++) {
        float x = curand_uniform(&localState);
        float y = curand_uniform(&localState);
        if (x * x + y * y < 1.0f)
            pointsInside++;
    }

    // Shared-memory tree reduction (as in NVIDIA original — no warp shuffle)
    extern __shared__ unsigned int sdata[];
    sdata[threadIdx.x] = pointsInside;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        results[blockIdx.x] = sdata[0];
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // Grid sizing: aim for ~10 blocks per SM, as in the NVIDIA original
    const unsigned int blocksPerSM = 10;
    int blockSize = 256;   // NVIDIA default (k_bsize_def)
    int gridSize  = blocksPerSM * prop.multiProcessorCount;

    std::cout << "GPU: "                    << prop.name                  << "\n";
    std::cout << "Max Threads per Block: "  << prop.maxThreadsPerBlock    << "\n";
    std::cout << "Multiprocessors: "        << prop.multiProcessorCount   << "\n";
    std::cout << "Using " << gridSize << " blocks, " << blockSize << " threads/block\n";

    int totalThreads = gridSize * blockSize;

    // Allocate global memory for curandState (48 B × totalThreads)
    curandState *d_rngStates = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rngStates, totalThreads * sizeof(curandState)));

    // Allocate per-block partial results
    Count *d_results = nullptr;
    CUDA_CHECK(cudaMalloc(&d_results, gridSize * sizeof(Count)));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // ── Launch 1: initialise RNG states ─────────────────────────────────────
    //    (timed together with computeValue to mirror how the NVIDIA sample
    //     measures elapsed time via sdkStartTimer before PiEstimator::operator())
    cudaEventRecord(start);

    initRNG<<<gridSize, blockSize>>>(d_rngStates, 12345u);
    CUDA_CHECK(cudaGetLastError());

    // ── Launch 2: estimate π with shared-memory reduction ───────────────────
    computeValue<<<gridSize, blockSize,
                   blockSize * sizeof(unsigned int)>>>(
        d_results, d_rngStates, seq_iter);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float kernel_time_ms = 0.f;
    cudaEventElapsedTime(&kernel_time_ms, start, stop);

    std::cout << "Kernel execution time: " << kernel_time_ms << " ms\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Copy partial sums back and reduce on host (as in NVIDIA original)
    std::vector<Count> h_results(gridSize);
    CUDA_CHECK(cudaMemcpy(h_results.data(), d_results,
                          gridSize * sizeof(Count), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_rngStates));
    CUDA_CHECK(cudaFree(d_results));

    Count total = 0;
    for (Count v : h_results) total += v;

    Count tests = (Count)seq_iter * (Count)totalThreads;
    std::cout << "Approximated PI using " << tests << " random tests\n";
    std::cout.precision(std::numeric_limits<double>::max_digits10);
    std::cout << "PI ~= " << 4.0 * (double)total / (double)tests << "\n";
    std::cout << "Tests per ms: " << (double)tests / kernel_time_ms << "\n";

    return 0;
}
