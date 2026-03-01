# Monte Carlo Pi with CUDA

Twelve CUDA implementations of the Monte Carlo π approximation, progressively optimized from a single-threaded baseline to ~550 billion samples/second on a Tesla T4.

**Blog post:** [Estimating π: A CUDA Optimization Case Study](https://kaiser1711.github.io/blog/cuda_pi.html)

## Versions

| # | Name | Key idea |
|---|------|----------|
| 1 | Naive | Single-threaded CPU-style baseline |
| 2 | Parallel blocks | One thread per block, no intra-block parallelism |
| 3 | Threads per block | Full block × grid parallelism |
| 4 | Warp shuffle reduction | Replace shared memory with `__shfl_down_sync` |
| 5 | Atomic | Global atomic counter — bottleneck demonstration |
| 6 | Philox float4 | cuRAND Philox RNG, 4 samples per thread per step |
| 7 | xorshift32 | Lightweight in-register PRNG |
| 8 | LCG | Linear congruential generator |
| 9 | Cooperative groups | Portable warp reduction via cooperative groups |
| 10 | LCG multistream (ILP) | Multiple independent LCG streams for ILP |
| 11 | I2F-free float conversion | Avoid int→float conversion overhead |
| 12 | NVIDIA sample style | Pattern from official CUDA Monte Carlo samples |

## Performance

![Performance Chart](performance_chart_comparison.jpg)

Benchmarked on Tesla T4 (AWS g4dn) and NVIDIA A10G (AWS g5). See the [blog post](https://kaiser1711.github.io/blog/cuda_pi.html) for a full breakdown.

## Build & Run

Each version is self-contained. Compile with `nvcc` and run:

```bash
nvcc version_07_xorshift/pi_v7.cu -o pi_v7 -O3 --use_fast_math
./pi_v7
```

To regenerate the performance chart (no GPU needed — results are hardcoded):

```bash
python plot_gpu_comparison.py
```

## License

[MIT](LICENSE)