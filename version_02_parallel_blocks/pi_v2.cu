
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

typedef unsigned int Count;

const int seq_iter = 100000;

// This kernel parallelises across multiple blocks (one thread per block) using the occupancy API.
// Each block independently accumulates seq_iter samples; the host sums per-block results.
__global__ void picount(Count *totals, int seq_iter) {
	// Define some shared memory: all threads in this block
	Count counter;

	// Unique ID of the thread
	int tid = blockIdx.x;

	// Initialize RNG
	curandState_t rng;
	curand_init(clock64(), tid, 0, &rng);

	// Initialize the counter
	counter = 0;

	// Computation loop
	for (int i = 0; i < seq_iter; i++) {
		float x = curand_uniform(&rng); // Random x position in [0,1]
		float y = curand_uniform(&rng); // Random y position in [0,1]
		counter += 1 - int(x * x + y * y); // Hit test
	}

	totals[tid] = counter;
}

int main(int argc, char **argv) {
	int numDev;


	cudaGetDeviceCount(&numDev);
	if (numDev < 1) {
		cout << "CUDA device missing! Do you need to use optirun?\n";
		return 1;
	}

	// Get device properties for optimal sizing
	cudaDeviceProp prop;
	CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

	// Calculate optimal block size
	int blockSize = 0;
	int maxGridSize = 0;
	CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&maxGridSize, &blockSize, picount, 0, seq_iter));

	// Adaptive grid size based on multiprocessors and available work
	int activeBlocks = min(maxGridSize, 2 * prop.multiProcessorCount);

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

	// v2 does seq_iter tests per block (blockSize==1)
	Count tests = (Count)seq_iter * (Count)activeBlocks; // threads per block is 1
	cout << "Approximated PI using " << tests << " random tests\n";

	// Set maximum precision for decimal printing
	cout.precision(std::numeric_limits<double>::max_digits10);
	cout << "PI ~= " << 4.0 * (double)total/(double)tests << endl;
	cout << "Tests per ms: " << tests/kernel_time_ms << endl;


	delete[] hOut;
	return 0;
}
