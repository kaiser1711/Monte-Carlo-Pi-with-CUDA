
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

// This kernel runs on a single thread (1 block, 1 thread) using curand default PRNG (XORWOW).
// Baseline: establishes the algorithm structure before any GPU parallelism is applied.
__global__ void picount(Count *totals, int seq_iter) {
	Count counter;

	// Initialize RNG
	curandState_t rng;
	curand_init(clock64(), 0, 0, &rng);

	// Initialize the counter
	counter = 0;

	// Computation loop
	for (int i = 0; i < seq_iter; i++) {
		float x = curand_uniform(&rng); // Random x position in [0,1]
		float y = curand_uniform(&rng); // Random y position in [0,1]
		counter += 1 - int(x * x + y * y); // Hit test
	}
	*totals = counter;
}

int main(int argc, char **argv) {

	// Allocate host and device memory to store the counters
	Count *hOut, *dOut;
	hOut = new Count; // Host memory
	CUDA_CHECK(cudaMalloc(&dOut, sizeof(Count))); // Device memory

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Record the start time
    cudaEventRecord(start, 0);


	// Launch kernel
	picount<<<1,1>>>(dOut,seq_iter);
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
	CUDA_CHECK(cudaMemcpy(hOut, dOut, sizeof(Count),cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaFree(dOut));

	// Compute total hits
	Count total = *hOut;

	Count tests = seq_iter;
	cout << "Approximated PI using " << tests << " random tests\n";

	// Set maximum precision for decimal printing
	cout.precision(std::numeric_limits<double>::max_digits10);
	cout << "PI ~= " << 4.0 * (double)total/(double)tests << endl;
	cout << "Tests per ms: " << tests/kernel_time_ms << endl;


	return 0;
}
