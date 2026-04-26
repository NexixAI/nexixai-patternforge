// Halide GPU Jacobi Benchmark with proper CUDA synchronization
//
// Compile:
//   g++ -std=c++17 -O2 -I$(HALIDE_DIR)/include -L$(HALIDE_DIR)/lib \
//       jacobi_halide.cpp -o jacobi_halide -lHalide -lpthread -ldl -lcuda -lcudart
//
// Or with the pip-installed Halide:
//   See build_and_run.sh

#include "Halide.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <vector>

using namespace Halide;

int main(int argc, char **argv) {
    int sizes[] = {256, 512, 1024, 2048};
    int num_sizes = 4;
    int iters = 50;
    int warmup = 10;

    printf("================================================================\n");
    printf("HALIDE GPU JACOBI (C++ with cudaDeviceSynchronize)\n");
    printf("================================================================\n\n");

    printf("%-8s %-14s %-14s\n", "N", "Halide GPU ms", "Correct");
    printf("----------------------------------------\n");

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

        // Target GPU
        Target target = get_host_target();
        target.set_feature(Target::CUDA);

        // Compile
        Buffer<float> output(N, N);

        // Warmup
        for (int i = 0; i < warmup; i++) {
            jacobi.realize(output, target);
            cudaDeviceSynchronize();  // EXPLICIT SYNC
        }

        // Benchmark with sync
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++) {
            jacobi.realize(output, target);
            cudaDeviceSynchronize();  // EXPLICIT SYNC after each iteration
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        // Copy result back to host for correctness check
        output.copy_to_host();

        // Correctness: check against CPU reference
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
                        printf("  Mismatch at (%d,%d): got %f, expected %f\n",
                               i, j, output(i, j), ref);
                    }
                }
            }
        }

        printf("%-8d %-14.4f %-14s\n", N, elapsed_ms,
               N <= 512 ? (correct ? "OK" : "FAIL") : "n/a");
    }

    printf("\n================================================================\n");
    return 0;
}
