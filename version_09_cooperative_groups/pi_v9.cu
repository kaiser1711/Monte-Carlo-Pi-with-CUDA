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
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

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

const Count WARP_SIZE = 32;
const Count MAX_WARPS_PER_BLOCK = 32;

// Reuse LCG from v8 for the per-thread sampling
__device__ unsigned int lcg(unsigned int *state) {
    *state = 1664525u * (*state) + 1013904223u;
    return *state;
}

// This kernel uses Cooperative Groups for a grid-wide synchronisation.
// After each block writes its partial sum to totals[], grid.sync() ensures all
// blocks are done. Block 0 then performs the final reduction in a single kernel
// call — no host-side loop over per-block results needed.
__global__ void picount(Count *totals, Count *grand_total, int seq_iter) {
    cg::grid_group grid = cg::this_grid();

    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    unsigned int state = (unsigned int)tid ^ (unsigned int)clock64();

    // Register accumulator — no shared memory touched inside the hot loop
    Count local = 0;

    for (int i = 0; i < seq_iter; i++) {
        float x = lcg(&state) / (float)UINT_MAX;
        float y = lcg(&state) / (float)UINT_MAX;
        local += (x * x + y * y <= 1.0f) ? 1 : 0;
    }

    // Feed register accumulator directly into warp-level reduction
    unsigned int lane    = threadIdx.x % WARP_SIZE;
    unsigned int warp_id = threadIdx.x / WARP_SIZE;
    Count val = local;
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset, WARP_SIZE);

    __shared__ Count warp_totals[MAX_WARPS_PER_BLOCK];
    if (lane == 0)
        warp_totals[warp_id] = val;
    __syncthreads();

    // Block-level partial sum written to global memory
    if (threadIdx.x == 0) {
        int num_warps = blockDim.x / WARP_SIZE;
        Count block_sum = 0;
        for (int i = 0; i < num_warps; i++)
            block_sum += warp_totals[i];
        totals[blockIdx.x] = block_sum;
    }

    // Grid-wide barrier: all blocks must reach this point before continuing.
    // This replaces the host-side loop that sums per-block results.
    grid.sync();

    // Block 0, thread 0 performs the final global reduction
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        Count sum = 0;
        for (int i = 0; i < (int)gridDim.x; i++)
            sum += totals[i];
        *grand_total = sum;
    }
}

int main(int argc, char **argv) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    if (!prop.cooperativeLaunch) {
        fprintf(stderr, "Error: device does not support cooperative launch (requires SM 6.0+)\n");
        return 1;
    }

    // Start with an occupancy-optimised block size
    int blockSize   = 0;
    int maxGridSize = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&maxGridSize, &blockSize, picount, 0, 0));
    blockSize = (blockSize / (int)WARP_SIZE) * (int)WARP_SIZE;
    if (blockSize < (int)WARP_SIZE) blockSize = (int)WARP_SIZE;
    if (blockSize > prop.maxThreadsPerBlock) blockSize = prop.maxThreadsPerBlock;

    // For cooperative launch the grid must fit entirely in the resident capacity.
    // cudaOccupancyMaxActiveBlocksPerMultiprocessor gives the per-SM limit.
    int maxBlocksPerSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocksPerSM, picount, blockSize, 0));
    int activeBlocks = maxBlocksPerSM * prop.multiProcessorCount;
    if (activeBlocks < 1) activeBlocks = 1;

    cout << "GPU: " << prop.name << endl;
    cout << "Max Threads per Block: " << prop.maxThreadsPerBlock << endl;
    cout << "Multiprocessors: " << prop.multiProcessorCount << endl;
    cout << "Using " << activeBlocks << " blocks, " << blockSize << " threads/block" << endl;

    // Per-block partial sums + single grand total
    Count *dOut, *dGrandTotal;
    CUDA_CHECK(cudaMalloc(&dOut,         sizeof(Count) * activeBlocks));
    CUDA_CHECK(cudaMalloc(&dGrandTotal,  sizeof(Count)));
    CUDA_CHECK(cudaMemset(dGrandTotal, 0, sizeof(Count)));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    // cudaLaunchCooperativeKernel is required for grid.sync() support
    int seq_iter_val = seq_iter;
    void *args[] = { (void*)&dOut, (void*)&dGrandTotal, (void*)&seq_iter_val };
    CUDA_CHECK(cudaLaunchCooperativeKernel((void*)picount, activeBlocks, blockSize, args, 0));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float kernel_time_ms;
    cudaEventElapsedTime(&kernel_time_ms, start, stop);
    cout << "Kernel execution time: " << kernel_time_ms << " ms" << endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Only need the single grand total — no host-side reduction loop
    Count total = 0;
    CUDA_CHECK(cudaMemcpy(&total, dGrandTotal, sizeof(Count), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dOut));
    CUDA_CHECK(cudaFree(dGrandTotal));

    Count tests = (Count)seq_iter * (Count)activeBlocks * (Count)blockSize;
    cout << "Approximated PI using " << tests << " random tests\n";
    cout.precision(std::numeric_limits<double>::max_digits10);
    cout << "PI ~= " << 4.0 * (double)total / (double)tests << endl;
    cout << "Tests per ms: " << tests / kernel_time_ms << endl;

    return 0;
}
