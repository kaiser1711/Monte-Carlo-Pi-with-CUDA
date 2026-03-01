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
#include <climits>  // for UINT_MAX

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

const int seq_iter = 100000;

// static compile-time limits; actual launch parameters computed dynamically
const Count WARP_SIZE = 32;
const Count MAX_WARPS_PER_BLOCK = 32;

// simple LCG PRNG (Numerical Recipes constants)
__device__ unsigned int lcg(unsigned int *state) {
    *state = 1664525u * (*state) + 1013904223u;
    return *state;
}

// v11 = v8 (LCG + register accumulator) with I2F-free float generation.
//
// NCU profiling of v8/v11-fma shows the bottleneck is MIO queue saturation (~47% of
// all stall cycles) from the LCG integer multiplies.  The explicit-FMA variant made
// no measurable difference (~0.4%) because the FP32 path was downstream of the MIO
// bottleneck and not on the critical path.
//
// A second MIO consumer is the I2F (integer-to-float) conversion instruction emitted
// for `lcg(&state) / (float)UINT_MAX` or `lcg(&state) * scale`.  Even with a
// precomputed scale constant, the compiler must emit I2F to convert the unsigned int
// result to float before the multiply.  I2F also routes through the MIO pipeline.
//
// Elimination: reinterpret the top 23 mantissa bits of the LCG output directly as a
// float in [1.0, 2.0) by ORing with the IEEE-754 bit pattern for 1.0f (exponent=127,
// mantissa=0), then subtracting 1.0f to land in [0.0, 1.0).  This emits:
//   LOP3 / SHR   — shift and mask (integer, but cheap ALU not MIO)
//   LOP3         — bitwise OR with 0x3f800000
//   FADD         — subtract 1.0f
// No I2F instruction at all.  Also combine with __fmaf_rn for the hit test.
__device__ __forceinline__ float uint_to_float01(unsigned int x) {
    // Place top 23 bits into mantissa of a float in [1.0, 2.0), subtract 1.0
    return __uint_as_float((x >> 9) | 0x3f800000u) - 1.0f;
}

__global__ void picount(Count *totals, int seq_iter) {
    // Unique ID of the thread
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    // Initialize PRNG state using tid and a clock seed
    unsigned int state = (unsigned int)tid ^ (unsigned int)clock64();

    // Register accumulator — no shared memory touched inside the hot loop
    Count local = 0;

    // Computation loop — I2F-free float conversion + explicit FMA hit test
    for (int i = 0; i < seq_iter; i++) {
        float x = uint_to_float01(lcg(&state));
        float y = uint_to_float01(lcg(&state));
        // __fmaf_rn(y, y, x*x): single FFMA instruction, one rounding step.
        local += (__fmaf_rn(y, y, x * x) <= 1.0f) ? 1 : 0;
    }

    // Feed register accumulator directly into warp-level reduction
    unsigned int lane = threadIdx.x % WARP_SIZE;
    unsigned int warp_id = threadIdx.x / WARP_SIZE;
    Count val = local;
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset, WARP_SIZE);
    }

    // The first thread in each warp writes the warp result
    __shared__ Count warp_totals[MAX_WARPS_PER_BLOCK];
    if (lane == 0) {
        warp_totals[warp_id] = val;
    }
    __syncthreads();

    // The first thread in the block sums only the active warps
    if (threadIdx.x == 0) {
        int num_warps = blockDim.x / WARP_SIZE;
        totals[blockIdx.x] = 0;
        for (int i = 0; i < num_warps; i++) {
            totals[blockIdx.x] += warp_totals[i];
        }
    }
}

int main(int argc, char **argv) {

    // Get device properties for optimal sizing
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // Calculate optimal block size
    int blockSize = 0;
    int maxGridSize = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&maxGridSize, &blockSize, picount, 0, seq_iter));

    // Ensure blockSize is a multiple of WARP_SIZE (32) for warp operations
    blockSize = (blockSize / WARP_SIZE) * WARP_SIZE;

    // Adaptive grid size based on multiprocessors
    int activeBlocks = min(maxGridSize, 2 * prop.multiProcessorCount);
    if (activeBlocks < 1) activeBlocks = 1;
    if (blockSize < 1) blockSize = 1;
    if (blockSize > prop.maxThreadsPerBlock) blockSize = prop.maxThreadsPerBlock;

    cout << "GPU: " << prop.name << endl;
    cout << "Max Threads per Block: " << prop.maxThreadsPerBlock << endl;
    cout << "Multiprocessors: " << prop.multiProcessorCount << endl;
    cout << "Using " << activeBlocks << " blocks, " << blockSize << " threads/block" << endl;

    // Allocate host and device memory to store the counters
    Count *hOut, *dOut;
    hOut = new Count[activeBlocks]; // Host memory
    CUDA_CHECK(cudaMalloc(&dOut, sizeof(Count)*activeBlocks)); // Device memory

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Record the start time
    cudaEventRecord(start, 0);

    // Launch kernel — no dynamic shared memory needed
    picount<<<activeBlocks,blockSize>>>(dOut,seq_iter);
    CUDA_CHECK(cudaGetLastError());      // Check for kernel launch errors
    CUDA_CHECK(cudaDeviceSynchronize()); // Wait for kernel to complete

    // Record the stop time
    cudaEventRecord(stop, 0);

    // Synchronize and measure the elapsed time
    cudaEventSynchronize(stop);
    float kernel_time_ms;
    cudaEventElapsedTime(&kernel_time_ms, start, stop);

    std::cout << "Kernel execution time: " << kernel_time_ms << " ms" << std::endl;

    // Clean up CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Copy back memory used on device and free
    CUDA_CHECK(cudaMemcpy(hOut, dOut, sizeof(Count)*activeBlocks,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dOut));

    // Compute total hits
    Count total = 0;
    for(int i=0; i<activeBlocks; i++)
    {
        total += hOut[i];
    }

    Count tests = (Count)seq_iter * (Count)activeBlocks * (Count)blockSize;
    cout << "Approximated PI using " << tests << " random tests\n";

    // Set maximum precision for decimal printing
    cout.precision(std::numeric_limits<double>::max_digits10);
    cout << "PI ~= " << 4.0 * (double)total/(double)tests << endl;
    cout << "Tests per ms: " << tests/kernel_time_ms << endl;

    delete[] hOut;

    return 0;
}
