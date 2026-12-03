# Direct optimizations to the GAP paper's reference kernels

The baseline is the unmodified OpenMP implementation from [GAP v1.0, commit e767504](https://github.com/sbeamer/gapbs/commit/e767504cd438e4e9fb53adc892af5d156556df22), the release cited by [the GAP paper](https://arxiv.org/abs/1508.03619). The build compiles original copies of `pr`, `cc`, and `tc`, then builds a second set with the [Noxans patch](experiments/gap_v1/kernels.patch). The [GAP license](experiments/gap_v1/LICENSE-GAP) covers the upstream code and is kept with the patch.

## Changes

- **PageRank.** GAP v1.0 assigns pull updates with `schedule(dynamic, 64)`. The patch reuses one OpenMP team for both loops in each round. It cuts the pull rows into `GAP_PR_RANGES_PER_THREAD` (default 4) contiguous ranges per thread, weighted by `vertices + incoming arcs`, and hands them out with `schedule(dynamic, 1)`. The contribution loop's barrier precedes all rank updates. The equal-vertex control uses the same parallel region and replaces the weighted boundaries with equal-size ranges. The first version used one range per thread with a static assignment; the PageRank numbers in the results table below are from that version. The current version was measured against stock GAP re-run in the same session: [PageRank re-run](results/gap_v1_pr_overdecomp/summary.csv) · [K pilot](results/gap_v1_pr_overdecomp/pilot_k.csv).
- **Connected Components.** GAP v1.0 uses its default OpenMP loop distribution for Shiloach–Vishkin root hooking. The patch assigns outgoing CSR rows using the same boundary search as PageRank. Hooking and compression are the upstream algorithms. The patch inherits concurrent accesses to parent labels and the convergence flag. Output validation on these inputs does not establish race freedom.
- **Triangle Counting.** GAP updates a moving cursor within a sorted adjacency row. The patch caches the prefixes of lower-ID neighbors and uses binary search if one eligible prefix is at least eight times longer. Other pairs use the original merge, and the original degree-relabeling heuristic still runs inside the kernel. The eligibility rule remains `u > v > w`.

## Method

- Use the four existing isolate-compacted Kron and Urand inputs at scales 14 and 16, generated with GAP's converter at `941462c`. Validate both input formats against the recorded edge-list checksum. Use the same host, Ubuntu image, GCC 13.3, and `-O3 -march=native -fopenmp` for stock and patched GAP. The GAP build uses C++11 and the Noxans MPI build uses C++20.
- Run OpenMP at 1, 2, 4, and 8 threads, with dynamic team resizing disabled and threads placed on nearby cores. Use two blocks of eight timed trials, reversing the variant order in the second block, with a discarded warm-up per block. Use the built-in GAP timer, which excludes graph loading and verification and includes each patch's setup. GAP v1.0 prints iteration progress inside the PageRank and Connected Components timers for both variants.
- Run GAP’s own verifier for every graph, variant, and thread count. Also verify every timed Connected Components trial. Check exact component and triangle counts against the previous independently verified counts. Keep the PageRank damping at 0.85, tolerance at `1e-4`, and cap at 1,000 iterations. Check its residual and matching iteration counts across the OpenMP variants.
- Use `mpi-fused`, `mpi-sparse`, and `mpi-adaptive` on the same graph edges, with 1, 2, and 4 ranks across the dedicated Docker containers. Use one thread per rank. Validate each MPI trial against the independent project verifiers and check exact counts or the PageRank residual. Compare solve time with unmodified GAP at the same worker count. MPI solve includes communication and collecting results. Setup includes rank-0 graph preparation, partitioning and distribution. Total includes both phases and their barrier. Each timer takes the maximum across ranks.

## Results

All 148 configurations passed verification. The matrix contains 2,368 measured trials. The table gives each patch's highest speedup among cases with a lower median in both trial blocks.

| Kernel | Graph | Threads | Unmodified GAP median | Patched median | Speedup | Lower median in both blocks |
|---|---|---:|---:|---:|---:|---:|
| PageRank | Kron, scale 14 | 2 | 2.365 ms | 2.025 ms | 1.17× | 6 / 16 |
| Connected Components | Kron, scale 16 | 2 | 6.255 ms | 5.880 ms | 1.06× | 5 / 16 |
| Triangle Counting | Urand, scale 16 | 4 | 43.785 ms | 38.515 ms | 1.14× | 11 / 16 |

The unmodified v1.0 PageRank kernel already distributes work in 64-vertex chunks. The patch's largest regression was on four-thread Urand at scale 16. The unmodified kernel took 4.025 ms, the equal-vertex control took 4.290 ms, and the edge-balanced patch took 6.260 ms. The full results include one- and two-thread tests, the PageRank control, and MPI scaling.

[Input manifest](results/gap_v1/inputs.csv) · [Verification](results/gap_v1/verification.csv) · [Raw trials](results/gap_v1/trials.csv) · [Summary](results/gap_v1/summary.csv)

The MPI-only repeat uses the archived stock GAP medians with no new OpenMP runs. The headline ratio is stock GAP time divided by MPI solve time. The matched total-time ratio and best available times use the same stock baseline. The new summary's `speedup_over_mpi_1` gives secondary total-time scaling. The archived summary's MPI `speedup_over_gap` uses its original total times. [Matched comparisons](results/gap_v1_mpi_phases/comparison.csv) · [Best times](results/gap_v1_mpi_phases/best.csv) · [Phase summary](results/gap_v1_mpi_phases/summary.csv) · [Total-time sanity check](results/gap_v1_mpi_phases/sanity.csv)

## Reproduce

Use the existing [cluster workspace](cluster/README.md), Python 3.11 or newer, and the four generated `data/gap_*.el` / `data/gap_*.txt` pairs with the `results/gap_reference/` manifests. The [earlier GAP comparison](GAP_COMPARISON.md#reproduction) reproduces those exact inputs. From the Linux workspace with the cluster and input files, run the script from the Noxans repository. Replace `REPO` with the path to that checkout.

```sh
curl -fL https://codeload.github.com/sbeamer/gapbs/tar.gz/e767504cd438e4e9fb53adc892af5d156556df22 -o gap-v1-source.tar.gz
sh REPO/scripts/run_gap_v1.sh gap-v1-source.tar.gz --verify-only
sh REPO/scripts/run_gap_v1.sh gap-v1-source.tar.gz --results results/gap_v1_reproduction
sh REPO/scripts/run_gap_v1.sh gap-v1-source.tar.gz --mpi-only --results results/gap_v1_mpi_phases_reproduction
```

The script creates temporary executables in the dedicated containers and stops the cluster on exit. The checks-only run builds both versions, checks tiny fixtures and the first benchmark graph, and verifies the four-rank launch. The measured run writes the input manifest, verification results, per-trial timings, and a summary with medians, IQRs, per-block medians, and speedups.
