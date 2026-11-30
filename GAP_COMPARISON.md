# Comparison with the official GAP reference

This earlier comparison used a later GAP revision. The [final baseline study](GAP_V1.md) uses the authors' v1.0 release cited by the paper.

This comparison runs the authors' unmodified `pr_spmv` (synchronous pull PageRank), `cc_sv` (Shiloach–Vishkin Connected Components), and `tc` (Triangle Counting). It uses [GAP commit 941462c](https://github.com/sbeamer/gapbs/tree/941462c7c42e786e4e006a9211b0576ef78d23f7). These are external baselines. The [optimization study](OPTIMIZATION_STUDY.md) compares the project's own serial, OpenMP, and MPI variants and remains a separate experiment.

The [GAP Connected Components scheduling experiment](GAP_CC_SCHEDULE.md) isolates one change directly in the reference kernel.

## Method

- GAP's converter generated two Kron and two Urand graphs at scales 14 and 16, with its default degree parameter of 16. The comparison compacts away isolated vertices and preserves all edges. Both programs read the resulting edge list, with a count header added in Noxans's input format. GAP marks the loaded graph undirected with `-s`. The input manifest records original scale, retained vertices, edge counts, removed isolates, and edge-list checksums.
- Both programs ran in the same Ubuntu 24.04 container on the AMD Ryzen 9 6900HX host. Both used GCC 13.3, `-O3 -march=native`, and OpenMP at one and four threads. GAP used its C++11 build and Noxans used C++20.
- Every mode ran two blocks of eight measured trials, with a warm-up per block and reversed mode order in the second block. Graph loading and verification are outside each tool's reported timer. Noxans includes its per-trial CSR preparation. GAP starts with its loaded undirected graph, and its Triangle Counting timing includes any degree relabeling it chooses during the trial.
- Both PageRank solvers use damping 0.85, a maximum of 1,000 iterations, and a convergence tolerance of `1e-4`. Removing isolates means there are no dangling vertices. GAP computes single-precision scores and Noxans uses double precision. Both independently check the fixed-point residual and the comparison requires equal iteration counts.
- GAP's own verifiers must pass. Noxans checks Connected Components against union-find and checks Triangle Counting against a serial reference. The harness compares component counts and triangle counts directly against GAP. Noxans TC benchmarks both ID and degree order on every input. Neither source changes mode based on the measured result.

## Results

Four-thread medians in milliseconds. The graph names show the generator scale. The vertex column gives the actual size after removing isolates.

| Graph | Vertices | PageRank GAP / Noxans | Connected Components GAP / Noxans | Triangle Counting GAP / Noxans ID order / Noxans degree order |
|---|---:|---:|---:|---:|
| Kron, scale 14 | 12,553 | 4.89 / 1.10 | 2.09 / 2.66 | 15.05 / 32.01 / 21.39 |
| Urand, scale 14 | 16,384 | 3.31 / 0.74 | 1.46 / 2.89 | 8.16 / 11.58 / 12.76 |
| Kron, scale 16 | 46,715 | 7.40 / 4.84 | 3.32 / 14.75 | 95.22 / 244.08 / 125.57 |
| Urand, scale 16 | 65,536 | 5.02 / 4.56 | 1.88 / 19.21 | 35.80 / 49.89 / 61.06 |

- Noxans PageRank led the four-thread medians on all four inputs. GAP's update loop hands out 16,384 vertices per chunk, so only one update chunk is available at scale 14. Noxans uses static OpenMP scheduling here. The larger Urand difference is small relative to trial variation. [GAP's PageRank loop](https://github.com/sbeamer/gapbs/blob/941462c7c42e786e4e006a9211b0576ef78d23f7/src/pr_spmv.cc)
- GAP's Shiloach–Vishkin baseline had lower Connected Components medians on all four inputs. The Noxans numbers include preparing undirected CSR inside the timer.
- GAP had lower four-thread Triangle Counting medians on all four inputs. Degree order still helped our implementation on Kron, and ID order worked better on Urand. These gains within Noxans remain distinct from the comparison against GAP.

All 24 cross-checks passed. Both PageRank solvers used nine iterations on the Kron graphs and six on the Urand graphs. Both tools agreed on the component and triangle counts at both thread counts. The comparison adds 56 configurations and 896 timed trials. [Inputs](results/gap_reference/inputs.csv) · [Cross-checks](results/gap_reference/verification.csv) · [Timing summary](results/gap_reference/summary.csv) · [Raw trials](results/gap_reference/trials.csv)

## Reproduction

From the Linux workspace containing `cluster/` and `data/`, place the GAP checkout at `gap-reference/gapbs`, copy the current Noxans `CMakeLists.txt` and `PDC_Project/` source into `gap-reference/noxans`, and copy `run_gap_comparison.sh`, `benchmark_gap.py`, `benchmark_cluster.py`, and `tune_cluster.py` from `scripts/` into `gap-reference/scripts`. Use the existing Noxans Compose image.

```sh
git clone https://github.com/sbeamer/gapbs.git gap-reference/gapbs
git -C gap-reference/gapbs checkout --detach 941462c7c42e786e4e006a9211b0576ef78d23f7
sh gap-reference/scripts/run_gap_comparison.sh
```

The script generates both graph formats under `data/`, writes the results to `results/gap_reference/`, and stops its container on exit. The optional final `PR_TOLERANCE` argument to `graphbench` is used for this comparison. The native project default remains `1e-10`.
