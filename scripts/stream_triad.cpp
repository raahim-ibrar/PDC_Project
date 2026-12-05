// STREAM-style triad a[i] = b[i] + s * c[i], used as the memory-bandwidth roof.
// Usage: stream_triad [elements] [repeats]. Prints the best bandwidth in GB/s.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include <vector>

int main(int argc, char** argv) {
    const long n = argc > 1 ? std::atol(argv[1]) : 1L << 25;  // 3 x 256 MiB
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 10;
    std::vector<double> a(n), b(n), c(n);
    // First touch in parallel so pages are spread across the threads that use them.
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) { a[i] = 0.0; b[i] = 1.0; c[i] = 2.0; }
    double best = 1e30;
    for (int r = 0; r < repeats; ++r) {
        const auto start = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) a[i] = b[i] + 3.0 * c[i];
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        best = std::min(best, seconds);
    }
    // Triad moves 3 arrays (read b, read c, write a); write-allocate traffic is not counted,
    // as in STREAM.
    std::printf("threads,%d,elements,%ld,best_s,%.6f,triad_GBps,%.2f,check,%.1f\n",
                omp_get_max_threads(), n, best, 3.0 * 8.0 * n / best / 1e9, a[n / 2]);
}
