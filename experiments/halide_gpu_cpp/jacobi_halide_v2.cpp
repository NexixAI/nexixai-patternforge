// Halide GPU Jacobi v2: Multiple sync strategies to find valid timing
//
// Tests three synchronization approaches:
// 1. cudaDeviceSynchronize() (runtime API - may miss driver API streams)
// 2. cuCtxSynchronize() (driver API - syncs entire context)
// 3. Force-read output value (guarantees kernel completed)

#include "Halide.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>

using namespace Halide;

int main(int argc, char **argv) {
    int sizes[] = {256, 512, 1024, 2048};
    int num_sizes = 4;
    int iters = 50;
    int warmup = 10;

    // Initialize CUDA driver API
    cuInit(0);

    printf("================================================================\n");
    printf("HALIDE GPU JACOBI v2: Sync Strategy Comparison\n");
    printf("================================================================\n\n");

    printf("%-8s %-16s %-16s %-16s %-10s\n",
           "N", "cudaSync (ms)", "cuCtxSync (ms)", "force-read (ms)", "Correct");
    printf("--------------------------------------------------------------------\n");

    for (int si = 0; si < num_sizes; si++) {
        int N = sizes[si];

        // Create input
        Buffer<float> input(N, N);
        srand(42 + si);
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                input(i, j) = ((rand() % 2) * 2.0f - 1.0f);

        // Define Jacobi stencil
        Var x("x"), y("y");
        Func clamped = BoundaryConditions::repeat_edge(input);
        Func jacobi("jacobi");
        jacobi(x, y) = (clamped(x-1, y) + clamped(x+1, y) +
                         clamped(x, y-1) + clamped(x, y+1)) / 4.0f;

        // GPU schedule
        Var xo("xo"), yo("yo"), xi("xi"), yi("yi");
        jacobi.gpu_tile(x, y, xo, yo, xi, yi, 32, 32,
                        TailStrategy::GuardWithIf);

        Target target = get_host_target();
        target.set_feature(Target::CUDA);

        Buffer<float> output(N, N);

        // Warmup
        for (int i = 0; i < warmup; i++) {
            jacobi.realize(output, target);
            cuCtxSynchronize();
        }

        // === Method 1: cudaDeviceSynchronize ===
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++) {
            jacobi.realize(output, target);
            cudaDeviceSynchronize();
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms_cuda = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        // === Method 2: cuCtxSynchronize ===
        t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++) {
            jacobi.realize(output, target);
            cuCtxSynchronize();
        }
        t1 = std::chrono::high_resolution_clock::now();
        double ms_ctx = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        // === Method 3: Force-read output value ===
        volatile float sink = 0;
        t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++) {
            jacobi.realize(output, target);
            output.copy_to_host();
            sink += output(0, 0);  // force actual read
        }
        t1 = std::chrono::high_resolution_clock::now();
        double ms_read = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        // Correctness
        output.copy_to_host();
        bool correct = true;
        if (N <= 512) {
            for (int i = 0; i < N && correct; i++) {
                for (int j = 0; j < N && correct; j++) {
                    float up    = input(std::max(i-1, 0), j);
                    float down  = input(std::min(i+1, N-1), j);
                    float left  = input(i, std::max(j-1, 0));
                    float right = input(i, std::min(j+1, N-1));
                    float ref = (up + down + left + right) / 4.0f;
                    if (std::abs(output(i, j) - ref) > 1e-5f) {
                        correct = false;
                    }
                }
            }
        }

        printf("%-8d %-16.4f %-16.4f %-16.4f %-10s\n",
               N, ms_cuda, ms_ctx, ms_read,
               N <= 512 ? (correct ? "OK" : "FAIL") : "n/a");

        // Bandwidth check
        double bytes = (double)N * N * 5 * 4;  // 4 reads + 1 write
        double bw_cuda = bytes / (ms_cuda / 1000.0) / 1e9;
        double bw_ctx = bytes / (ms_ctx / 1000.0) / 1e9;
        double bw_read = bytes / (ms_read / 1000.0) / 1e9;
        printf("         BW: cuda=%.0f ctx=%.0f read=%.0f GB/s (3090 peak=936)\n",
               bw_cuda, bw_ctx, bw_read);
    }

    printf("\n================================================================\n");
    printf("If cuda and ctx show ~0.002ms but read shows >>0.002ms,\n");
    printf("then cudaDeviceSynchronize/cuCtxSynchronize are not syncing.\n");
    printf("The force-read method is the ground truth.\n");
    printf("================================================================\n");

    return 0;
}
