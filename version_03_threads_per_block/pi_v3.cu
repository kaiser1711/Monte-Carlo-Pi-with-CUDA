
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

// static constants not referenced; grid threads figured at runtime
const Count WARP_SIZE = 32;

// This kernel adds multiple threads per block. Each thread has its own shared-memory slot;
// thread 0 performs a sequential tree reduction across all block slots at the end.
__global__ void picount(Count *totals, int seq_iter) {
	// Define some shared memory: all threads in this block
	extern __shared__ Count counter[];

	// Unique ID of the thread
	int tid = threadIdx.x + blockIdx.x * blockDim.x;

	// Initialize RNG
	curandState_t rng;
	curand_init(clock64(), tid, 0, &rng);

	// Initialize the counter
	counter[threadIdx.x] = 0;

	// Computation loop
	for (int i = 0; i < seq_iter; i++) {
		float x = curand_uniform(&rng); // Random x position in [0,1]
		float y = curand_uniform(&rng); // Random y position in [0,1]
		counter[threadIdx.x] += 1 - int(x * x + y * y); // Hit test
	}

	__syncthreads();

	// The first thread in *every block* should sum the results
	if (threadIdx.x == 0) {
		// Reset count for this block
		totals[blockIdx.x] = 0;
		// Accumulate results
		for (int i = 0; i < blockDim.x; i++) {
			totals[blockIdx.x] += counter[i];
		}
	}
}

int main(int argc, char **argv) {


	// Get device properties for optimal sizing
	cudaDeviceProp prop;
	CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

	// Set block size to half max to fit 2 blocks per SM
	int blockSize = prop.maxThreadsPerBlock;
	
	// Ensure blockSize is a multiple of WARP_SIZE (32) for warp operations
	blockSize = (blockSize / WARP_SIZE) * WARP_SIZE;

	// Set grid to exactly 2 blocks per SM
	int activeBlocks = prop.multiProcessorCount;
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


	// Determine shared memory size and launch kernel
	size_t sharedBytes = blockSize * sizeof(Count);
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

	// ensure multiplication happens in 64-bit to avoid overflow
	Count tests = (Count)seq_iter * (Count)activeBlocks * (Count)blockSize;
	cout << "Approximated PI using " << tests << " random tests\n";

	// Set maximum precision for decimal printing
	cout.precision(std::numeric_limits<double>::max_digits10);
	cout << "PI ~= " << 4.0 * (double)total/(double)tests << endl;
	cout << "Tests per ms: " << tests/kernel_time_ms << endl;


	delete[] hOut;
	return 0;
}
