#include <iostream>
#include <limits>
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <chrono>
#include <fstream>
#include <random>
#include <cstring>
#include <cuda_runtime.h>
#include <climits>

using namespace std;

// CUDA error checking macro
#define CUDA_CHECK(call) do { \
    cudaError_t error = call; \
    if (error != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d code=%d, reason: %s\n", __FILE__, __LINE__, error, cudaGetErrorString(error)); \
        exit(1); \
    } \
} while(0)

typedef unsigned long long Count;

// seq_iter must be divisible by STREAMS
const int seq_iter = 100000;
const int STREAMS   = 4;        // independent LCG chains per thread

const Count WARP_SIZE = 32;
const Count MAX_WARPS_PER_BLOCK = 32;

__device__ __forceinline__ unsigned int lcg_step(unsigned int s) {
    return 1664525u * s + 1013904223u;       // Numerical Recipes
}

// Separate LCG parameters for the y-streams so cross-stream (x,y) pairs are
// statistically independent. Using the same (a,c) for all streams would make
// x and y linearly correlated (LCG hyperplane problem), biasing the π estimate.
__device__ __forceinline__ unsigned int lcg_step_y(unsigned int s) {
    return 1103515245u * s + 12345u;          // glibc / BSD
}

// This kernel runs STREAMS independent LCG chains per thread.
// The GPU instruction scheduler sees STREAMS independent multiply-add chains
// and interleaves their instructions to hide the ~6-cycle multiply latency —
// achieving near-peak arithmetic throughput at LCG's low operation cost.
// Combined with a register accumulator (no shared memory in the hot loop).
__global__ void picount(Count *totals, int seq_iter) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    unsigned long long clk = clock64();

    // Seed each stream with a different offset so they produce independent sequences
    unsigned int s0 = (unsigned int)tid ^ (unsigned int)( clk        & 0xffffffffu);
    unsigned int s1 = (unsigned int)tid ^ (unsigned int)((clk >> 8)  & 0xffffffffu) ^ 0x12345678u;
    unsigned int s2 = (unsigned int)tid ^ (unsigned int)((clk >> 16) & 0xffffffffu) ^ 0x87654321u;
    unsigned int s3 = (unsigned int)tid ^ (unsigned int)((clk >> 24) & 0xffffffffu) ^ 0xdeadbeefu;

    // Warm up each stream to decorrelate seeds
    s0 = lcg_step(s0); s0 = lcg_step(s0);
    s1 = lcg_step(s1); s1 = lcg_step(s1);
    s2 = lcg_step(s2); s2 = lcg_step(s2);
    s3 = lcg_step(s3); s3 = lcg_step(s3);

    Count local = 0;
    // scale = 1/2^32: maps [0, UINT_MAX] to [0, 1) — exclusive upper bound vs / (float)UINT_MAX
    const float scale = 1.0f / 4294967296.0f;

    // Each iteration advances all 4 streams — the scheduler interleaves the
    // 4 independent chains to hide multiply latency.
    // s0/s2 are x-streams (multiplier A), s1/s3 are y-streams (multiplier B).
    // Different (a,c) makes x and y statistically independent, avoiding the
    // LCG hyperplane correlation that would arise from cross-pairing same-family streams.
    for (int i = 0; i < seq_iter / STREAMS; i++) {
        s0 = lcg_step(s0);   float x0 = s0 * scale;
        s1 = lcg_step_y(s1); float y0 = s1 * scale;
        s2 = lcg_step(s2);   float x1 = s2 * scale;
        s3 = lcg_step_y(s3); float y1 = s3 * scale;

        s0 = lcg_step(s0);   float x2 = s0 * scale;
        s1 = lcg_step_y(s1); float y2 = s1 * scale;
        s2 = lcg_step(s2);   float x3 = s2 * scale;
        s3 = lcg_step_y(s3); float y3 = s3 * scale;

        local += (x0*x0 + y0*y0 <= 1.0f) ? 1 : 0;
        local += (x1*x1 + y1*y1 <= 1.0f) ? 1 : 0;
        local += (x2*x2 + y2*y2 <= 1.0f) ? 1 : 0;
        local += (x3*x3 + y3*y3 <= 1.0f) ? 1 : 0;
    }

    // Feed the register accumulator directly into the warp-shuffle reduction —
    // no shared memory write needed since each thread only reads its own value.
    unsigned int lane    = threadIdx.x % WARP_SIZE;
    unsigned int warp_id = threadIdx.x / WARP_SIZE;
    Count val = local;
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset, WARP_SIZE);

    __shared__ Count warp_totals[MAX_WARPS_PER_BLOCK];
    if (lane == 0)
        warp_totals[warp_id] = val;
    __syncthreads();

    if (threadIdx.x == 0) {
        int num_warps = blockDim.x / WARP_SIZE;
        totals[blockIdx.x] = 0;
        for (int i = 0; i < num_warps; i++)
            totals[blockIdx.x] += warp_totals[i];
    }
}

int main(int argc, char **argv) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    int blockSize   = 0;
    int maxGridSize = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&maxGridSize, &blockSize, picount, 0, seq_iter));

    blockSize = (blockSize / (int)WARP_SIZE) * (int)WARP_SIZE;

    int activeBlocks = min(maxGridSize, 2 * prop.multiProcessorCount);
    if (activeBlocks < 1) activeBlocks = 1;
    if (blockSize   < 1) blockSize   = 1;
    if (blockSize > prop.maxThreadsPerBlock) blockSize = prop.maxThreadsPerBlock;

    cout << "GPU: " << prop.name << endl;
    cout << "Max Threads per Block: " << prop.maxThreadsPerBlock << endl;
    cout << "Multiprocessors: " << prop.multiProcessorCount << endl;
    cout << "Using " << activeBlocks << " blocks, " << blockSize << " threads/block" << endl;

    Count *hOut, *dOut;
    hOut = new Count[activeBlocks];
    CUDA_CHECK(cudaMalloc(&dOut, sizeof(Count) * activeBlocks));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    picount<<<activeBlocks, blockSize>>>(dOut, seq_iter);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float kernel_time_ms;
    cudaEventElapsedTime(&kernel_time_ms, start, stop);
    cout << "Kernel execution time: " << kernel_time_ms << " ms" << endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    CUDA_CHECK(cudaMemcpy(hOut, dOut, sizeof(Count) * activeBlocks, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dOut));

    Count total = 0;
    for (int i = 0; i < activeBlocks; i++)
        total += hOut[i];
    delete[] hOut;

    Count tests = (Count)seq_iter * (Count)activeBlocks * (Count)blockSize;
    cout << "Approximated PI using " << tests << " random tests\n";
    cout.precision(std::numeric_limits<double>::max_digits10);
    cout << "PI ~= " << 4.0 * (double)total / (double)tests << endl;
    cout << "Tests per ms: " << tests / kernel_time_ms << endl;

    return 0;
}
