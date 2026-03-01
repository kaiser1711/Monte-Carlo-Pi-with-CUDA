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

// constants not needed; occupancy will choose blocks/threads
// no warp-size constant needed in this version

// This kernel demonstrates atomic accumulation: all threads in a block update a single
// __shared__ counter via atomicAdd, trading warp-level reduction for simpler code.
__global__ void picount(Count *totals, int seq_iter) {
	// Define some shared memory: all threads in this block
    __shared__ Count shared_counter; // single counter per block

    // Unique ID of the thread
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    // Initialize RNG
    curandState_t rng;
    curand_init(clock64(), tid, 0, &rng);

    // Initialize the shared counter
    if (threadIdx.x == 0) {
        shared_counter = 0;
    }
    __syncthreads();

    // Computation loop
    for (int i = 0; i < seq_iter; i++) {
        float x = curand_uniform(&rng); // Random x position in [0,1]
        float y = curand_uniform(&rng); // Random y position in [0,1]
        atomicAdd(&shared_counter, (x * x + y * y <= 1.0f) ? 1 : 0); // Hit test: update shared counter
    }
    __syncthreads();

    // The first thread in the block should store the result
    if (threadIdx.x == 0) {
        totals[blockIdx.x] = shared_counter;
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


	// Launch kernel
	picount<<<activeBlocks,blockSize>>>(dOut,seq_iter);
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
