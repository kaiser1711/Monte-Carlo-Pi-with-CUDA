#include <iostream>
#include <limits>
#include <cuda.h>
#include <curand_kernel.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <chrono>
#include <fstream>
#include <random>
#include <cstring>
#include <cuda_runtime.h>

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

// static compile-time maxima (not used for sizing)
const Count WARP_SIZE = 32;
const Count MAX_WARPS_PER_BLOCK = 32; // support up to 32 warps (1024 threads)

// This kernel uses curand Philox 4x32-10 to generate 4 samples per RNG call (curand_uniform4),
// striding the loop by 4 to amortise the RNG overhead and increase arithmetic throughput.
__global__ void picount(Count *totals, int seq_iter) {
	// Define dynamic shared memory sized at launch
	extern __shared__ Count counter[];

	// Unique ID of the thread
	int tid = threadIdx.x + blockIdx.x * blockDim.x;

	// Initialize RNG
	curandStatePhilox4_32_10_t rng;
	curand_init(clock64(), tid, 0, &rng);

	// Initialize the counter
	counter[threadIdx.x] = 0;

	// Computation loop
	for (int i = 0; i < seq_iter; i += 4) {
        float4 x = curand_uniform4(&rng);
        float4 y = curand_uniform4(&rng);
        counter[threadIdx.x] += (x.x * x.x + y.x * y.x <= 1.0f) +
                       (x.y * x.y + y.y * y.y <= 1.0f) +
                       (x.z * x.z + y.z * y.z <= 1.0f) +
                       (x.w * x.w + y.w * y.w <= 1.0f);
    }

	__syncthreads();

   // Warp-level reduction
    unsigned int lane = threadIdx.x % WARP_SIZE;
    unsigned int warp_id = threadIdx.x / WARP_SIZE;
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        counter[threadIdx.x] += __shfl_down_sync(0xffffffff, counter[threadIdx.x], offset, WARP_SIZE);
    }

    // The first thread in each warp should sum the warp results
    __shared__ Count warp_totals[MAX_WARPS_PER_BLOCK];
    if (lane == 0) {
        warp_totals[warp_id] = counter[threadIdx.x];
    }
    __syncthreads();

    // The first thread in the block should sum the warp totals
    if (threadIdx.x == 0) {
        totals[blockIdx.x] = 0;
        for (int i = 0; i < MAX_WARPS_PER_BLOCK; i++) {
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

    // pass shared memory size when launching kernel
    size_t sharedBytes = blockSize * sizeof(Count);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Record the start time
    cudaEventRecord(start, 0);


	// Launch kernel with dynamic shared memory
	picount<<<activeBlocks,blockSize,sharedBytes>>>(dOut,seq_iter);
	CUDA_CHECK(cudaGetLastError());     // Check for kernel launch errors
	CUDA_CHECK(cudaDeviceSynchronize()); // Wait for kernel to complete and check for runtime errors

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
