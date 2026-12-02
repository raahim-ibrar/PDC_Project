CS-3006 FINAL PROJECT REPORT  /  SECTION B  /  PAPER 5

# Optimizing the GAP Reference Kernels

Team Noxans | Raahim Ibrar (23i-0612), Talal Shahid (23i-0594), Ibrahim Babar (23i-0040)

Scott Beamer, Krste Asanović, and David A. Patterson, [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619), version 4.

### Abstract

We optimized PageRank, Weakly Connected Components, and Triangle Counting directly in GAP v1.0, the release cited by the paper. We compared each patch with the unmodified OpenMP kernel under matched conditions on four GAP-generated graphs. PageRank reached **1.17×** on Kron 14 at 2 threads (2.365 to 2.025 ms). Components reached **1.06×** on Kron 16 at 2 threads (6.255 to 5.880 ms). Triangles reached **1.14×** on Urand 16 at 4 threads (43.785 to 38.515 ms). We also compared the MPI implementations with unmodified GAP at equal worker counts. MPI was faster in 5 of 36 comparisons by solve time and 2 by total time.

### Graph problems and scope

GAP supplies graph problems, input families, reference code, and verification rules so different systems can be compared. PageRank assigns an importance score to every vertex. Weakly Connected Components groups vertices that are joined by paths with edge directions ignored. Triangle Counting counts sets of three pairwise adjacent vertices. We study these three kernels using unweighted inputs and scaled Kron and Urand graphs. The other GAP kernels are breadth-first search, single-source shortest paths, and betweenness centrality.

### Implementation and attribution

| Source | Role in the project |
| --- | --- |
| GAP v1.0 | Author-provided CSR, input and timed harness, kernels, and verifiers. |
| Noxans OpenMP patch | Work-balanced PageRank and Connected Components and adaptive Triangle Counting. |
| Noxans MPI | Distributed adjacency, rank-to-rank communication, and separate timing and verification. |

The public repository includes the source patch, the pinned baseline identity, and the trial data. The independent serial solvers serve as references for correctness. [Study and reproduction commands](GAP_V1.md)

```text
PR  snapshot contributions -> pull ranges -> reduce error
CC  hook roots over ranges -> compress paths -> repeat on change
TC  choose eligible prefixes -> merge or search -> sum counts
```

## Direct changes to GAP v1.0

### PageRank

In each synchronous iteration, GAP first snapshots every vertex's outgoing contribution. It then accumulates contributions from each destination's incoming neighbors and applies damping. v1.0 uses dynamic chunks of 64 destination rows. We use one OpenMP team for both loops in each iteration, with a barrier after the contribution snapshot. The pull loop uses contiguous ranges balanced by incoming arcs. An equal-vertex control uses the same team structure to isolate the effect of weighting the ranges.

### Weakly Connected Components

GAP's Shiloach-Vishkin algorithm repeatedly hooks larger component roots to smaller labels and shortens parent chains. We replace its default OpenMP loop assignment for hooking with contiguous ranges balanced by outgoing arcs. Hooking and compression follow the upstream rules. The checks verify both that each component is connected and that each edge joins vertices carrying the same label.

### Triangle Counting

GAP intersects sorted neighbor lists and counts each triangle once under u > v > w. We cache each row's count of neighbors with smaller IDs. For a candidate edge (u, v), both eligible prefixes end before v. We search the longer prefix from a moving cursor if it is at least eight times longer. GAP's merge handles other pairs. GAP's existing degree-relabeling heuristic is retained.

### Work and setup cost

PageRank performs O(V + E) work per round. The Connected Components hooking phase scans all outgoing arcs per round, and path-compression work depends on the parent chains. Both scheduling patches build ranges once per call in O(T log V) boundary-search work for T threads. Each cut uses the CSR prefix v + offset[v], which assigns work even to isolates. Triangle Counting adds one prefix lookup per row and a temporary O(V) array. Its search path targets pairs with very unequal prefix lengths.

### Parallel efficiency

| Graph | Kernel | Stock GAP 2/4/8T | Patched GAP 2/4/8T | MPI 1/2/4R |
| --- | --- | --- | --- | --- |
| Kron 14 | PageRank | 99% / 100% / 75% | 117% / 89% / 72% | 117% / 85% / 46% |
| Kron 14 | Components | 74% / 74% / 52% | 72% / 75% / 49% | 61% / 12% / 9% |
| Kron 14 | Triangles | 99% / 95% / 72% | 97% / 89% / 76% | 46% / 25% / 21% |
| Urand 14 | PageRank | 96% / 80% / 71% | 94% / 76% / 60% | 107% / 66% / 26% |
| Urand 14 | Components | 73% / 78% / 64% | 89% / 72% / 60% | 68% / 12% / 6% |
| Urand 14 | Triangles | 99% / 94% / 90% | 106% / 94% / 91% | 103% / 39% / 24% |
| Kron 16 | PageRank | 95% / 95% / 78% | 100% / 100% / 65% | 109% / 88% / 54% |
| Kron 16 | Components | 75% / 58% / 50% | 80% / 61% / 52% | 57% / 15% / 10% |
| Kron 16 | Triangles | 100% / 96% / 81% | 99% / 96% / 82% | 38% / 20% / 14% |
| Urand 16 | PageRank | 95% / 92% / 73% | 99% / 57% / 54% | 87% / 67% / 33% |
| Urand 16 | Components | 90% / 90% / 66% | 91% / 93% / 64% | 65% / 11% / 6% |
| Urand 16 | Triangles | 104% / 79% / 91% | 103% / 87% / 91% | 103% / 35% / 22% |

For E = S/P, OpenMP uses each build's own 1-thread median divided by its P-thread median for S, while MPI uses stock GAP's 1-thread median divided by MPI solve time at P ranks. MPI efficiency can exceed 100% because it also captures differences between implementations. At four ranks, Components achieved only 6–10% across the four graphs, where repeated label exchanges add to the cost of convergence.

## Experimental setup and validation

### Inputs and platform

GAP's converter at [commit 941462c](https://github.com/sbeamer/gapbs/tree/941462c7c42e786e4e006a9211b0576ef78d23f7) generated Kron and Urand at scales 14 and 16. Kron has a skewed degree distribution and Urand is more uniform. Both GAP v1.0 builds and the MPI solvers loaded identical checksum-verified edge lists compacted to remove isolated vertices.

| Graph | Active vertices | Stored arcs | Components | Triangles |
| --- | --- | --- | --- | --- |
| Kron 14 | 12,553 | 425,860 | 6 | 2,862,425 |
| Urand 14 | 16,384 | 523,720 | 1 | 5,356 |
| Kron 16 | 46,715 | 1,819,292 | 14 | 15,656,307 |
| Urand 16 | 65,536 | 2,096,552 | 1 | 5,364 |

Table 1. Each undirected edge is stored in both directions. The scale is the generator input.

The AMD Ryzen 9 6900HX host had eight physical cores and 16 GiB of installed RAM. Docker Engine in WSL 2 saw 7.35 GiB, shared by four Ubuntu 24.04 containers with no individual memory caps. WSL used its default memory setting. The measured builds used GCC 13.3, Open MPI 4.1.6, and -O3 -march=native -fopenmp, with -std=c++11 for GAP and -std=c++20 for MPI. Each MPI rank used one thread.

### Measurements and correctness

OpenMP uses 1, 2, 4, and 8 threads with fixed-size teams pinned to cores. MPI uses 1, 2, and 4 ranks. Each configuration uses two blocks of eight trials with one discarded warm-up per block. The OpenMP variant order and MPI rank-count order reverse in the second blocks. GAP's timer includes patch setup and excludes graph loading and verification. The original matrix contains 148 configurations and 2,368 measured trials. Phase timing repeats the 36 MPI configurations only, yielding 576 additional measured trials.

GAP verification passed for every build and thread count, including the PageRank control, and for every timed Components trial. MPI used independent project verifiers. Both tools matched exact counts and used PageRank damping 0.85, a 1,000-iteration cap, and residual tolerance 1e-4. GAP schedules matched their iteration counts. [Verification data](results/gap_v1/verification.csv)

### Hand-checked fixtures

The directed cycle has edges 0 → 1, 1 → 2, 2 → 0. Each vertex gets the same incoming share and teleport term, so its PageRank is 1/3. GAP symmetrizes the cycle, giving equal scores by symmetry, one component {0,1,2}, and one triangle {0,1,2}. [Cycle input](data/cycle.txt)

| Cycle | Expected | Stock GAP (8T) | Patched GAP (8T) | MPI (4R) |
| --- | --- | --- | --- | --- |
| PageRank | 1/3 each | Verifier PASS | Verifier PASS | Residual 0 |
| Components | 1 component | 1 | 1 | 1 |
| Triangles | 1 triangle | 1 | 1 | See fixture below |

The MPI triangles fixture has undirected edges 0–1, 0–2, 0–3, 1–2, 1–3, and 4–5 after removing duplicates and loops. Vertex 6 is isolated. The components are {0,1,2,3}, {4,5}, and {6}, and the triangles are {0,1,2} and {0,1,3}. The four-rank solvers returned 3 components and 2 triangles. [Triangles input](data/triangles.txt) · [GAP checks](scripts/benchmark_gap_v1.py) · [MPI checks](scripts/benchmark_cluster.py)

## Direct speedups over unmodified GAP

Reported speedup divides the unmodified GAP median by the patched median at the same thread count. Values above 1 indicate a lower patched time.

| Graph | Threads | PageRank | Components | Triangles |
| --- | --- | --- | --- | --- |
| Kron 14 | 4 | 1.160 → 1.320 (0.88×) | 0.785 → 0.760 (1.03×) | 16.310 → 16.805 (0.97×) |
| Kron 14 | 8 | 0.775 → 0.820 (0.95×) | 0.550 → 0.580 (0.95×) | 10.680 → 9.760 (1.09×) |
| Urand 14 | 4 | 1.055 → 1.090 (0.97×) | 0.850 → 0.925 (0.92×) | 8.240 → 8.255 (1.00×) |
| Urand 14 | 8 | 0.590 → 0.695 (0.85×) | 0.520 → 0.550 (0.95×) | 4.325 → 4.260 (1.02×) |
| Kron 16 | 4 | 5.475 → 5.140 (1.07×) | 4.095 → 3.840 (1.07×) | 103.360 → 100.445 (1.03×) |
| Kron 16 | 8 | 3.320 → 3.940 (0.84×) | 2.340 → 2.255 (1.04×) | 61.280 → 58.850 (1.04×) |
| Urand 16 | 4 | 4.025 → 6.260 (0.64×) | 2.990 → 2.920 (1.02×) | 43.785 → 38.515 (1.14×) |
| Urand 16 | 8 | 2.550 → 3.310 (0.77×) | 2.035 → 2.115 (0.96×) | 19.050 → 18.570 (1.03×) |

Table 2. Median milliseconds, GAP → patched (speedup). The full 1- to 8-thread comparison and IQRs are in the [summary CSV](results/gap_v1/summary.csv). The two-thread PageRank and Components results quoted in the abstract are also in the [GAP v1.0 study](GAP_V1.md).

### Repeatability and regressions

**PageRank.** The patched median was lower in 7 of 16 cases, with a lower median in both blocks in 6. The lowest speedup was 0.64× on Urand 16 at 4 threads (4.025 to 6.260 ms).

**Components.** The patched median was lower in 8 of 16 cases, with a lower median in both blocks in 5. The lowest speedup was 0.92× on Urand 14 at 4 threads (0.850 to 0.925 ms).

**Triangles.** The patched median was lower in 14 of 16 cases, with a lower median in both blocks in 11. The lowest speedup was 0.97× on Kron 14 at 4 threads (16.310 to 16.805 ms).

**Trial variation.** The median gain exceeded the larger of the two interquartile ranges in 4 of 16 PageRank cases, 1 of 16 Components cases, and 5 of 16 Triangles cases. All three headline gains cleared this descriptive threshold.

The stock v1.0 PageRank loop already offers many 64-vertex chunks, so it can keep multiple threads busy even on the smaller graphs. Connected Components edge counts estimate scanning work, while the number of successful hooks and convergence rounds can vary with thread ordering. Triangle Counting saves scans on skewed pairs but still pays for prefix preparation and checks on every graph.

## MPI against unmodified GAP

Each rank owns contiguous CSR rows. PageRank exchanges contributions each round. Connected Components sends changed labels to subscribers. Triangle Counting fetches forward rows in batches and reduces the local counts.

| Graph | Kernel | 1T / 1R | 2T / 2R | 4T / 4R |
| --- | --- | --- | --- | --- |
| Kron 14 | PageRank | 4.660 / 3.978 / 4.136<br>1.17× / 1.13× | 2.365 / 2.727 / 3.416<br>0.87× / 0.69× | 1.160 / 2.532 / 3.649<br>0.46× / 0.32× |
| Kron 14 | Components | 2.310 / 3.781 / 56.720<br>0.61× / 0.04× | 1.560 / 9.559 / 75.388<br>0.16× / 0.02× | 0.785 / 6.651 / 62.634<br>0.12× / 0.01× |
| Kron 14 | Triangles | 61.720 / 134.303 / 174.343<br>0.46× / 0.35× | 31.055 / 123.938 / 156.930<br>0.25× / 0.20× | 16.310 / 74.256 / 103.154<br>0.22× / 0.16× |
| Urand 14 | PageRank | 3.355 / 3.141 / 3.508<br>1.07× / 0.96× | 1.745 / 2.530 / 3.452<br>0.69× / 0.51× | 1.055 / 3.192 / 4.930<br>0.33× / 0.21× |
| Urand 14 | Components | 2.660 / 3.894 / 73.164<br>0.68× / 0.04× | 1.810 / 10.677 / 81.723<br>0.17× / 0.02× | 0.850 / 10.755 / 88.966<br>0.08× / 0.01× |
| Urand 14 | Triangles | 30.980 / 30.172 / 79.597<br>1.03× / 0.39× | 15.705 / 39.493 / 84.763<br>0.40× / 0.19× | 8.240 / 32.364 / 80.449<br>0.25× / 0.10× |
| Kron 16 | PageRank | 20.795 / 19.049 / 20.738<br>1.09× / 1.00× | 10.935 / 11.848 / 14.332<br>0.92× / 0.76× | 5.475 / 9.686 / 12.597<br>0.57× / 0.43× |
| Kron 16 | Components | 9.430 / 16.667 / 273.451<br>0.57× / 0.03× | 6.255 / 31.345 / 296.230<br>0.20× / 0.02× | 4.095 / 24.802 / 304.566<br>0.17× / 0.01× |
| Kron 16 | Triangles | 398.410 / 1046.129 / 1225.226<br>0.38× / 0.33× | 199.895 / 1020.571 / 1181.717<br>0.20× / 0.17× | 103.360 / 722.624 / 896.546<br>0.14× / 0.12× |
| Urand 16 | PageRank | 14.870 / 17.018 / 19.523<br>0.87× / 0.76× | 7.820 / 11.124 / 14.544<br>0.70× / 0.54× | 4.025 / 11.166 / 16.714<br>0.36× / 0.24× |
| Urand 16 | Components | 10.765 / 16.486 / 340.293<br>0.65× / 0.03× | 5.965 / 47.350 / 385.564<br>0.13× / 0.02× | 2.990 / 45.955 / 391.186<br>0.07× / 0.01× |
| Urand 16 | Triangles | 138.615 / 134.253 / 347.571<br>1.03× / 0.40× | 66.510 / 195.996 / 393.065<br>0.34× / 0.17× | 43.785 / 159.594 / 367.943<br>0.27× / 0.12× |

Table 3. Each cell gives stock GAP / MPI solve / MPI total in median ms, then GAP ÷ MPI solve / GAP ÷ MPI total. T is OpenMP threads and R is MPI ranks. Ratios above 1 favor MPI. [Matched comparisons CSV](results/gap_v1_mpi_phases/comparison.csv)

### Timing boundaries

Stock GAP starts with loaded CSR. MPI setup covers rank-0 graph preparation, partitioning and distribution. Solve starts after a barrier and includes kernel communication and result collection. Total spans setup, the barrier and solve. Each time is the maximum across ranks. The phase maxima can come from different ranks. Graph loading and verification are outside the MPI timers.

For one-rank Kron 14 Components, setup includes rank 0 building undirected CSR with `undirected_view` and accounts for 52.372 ms of the 56.720 ms total median, with a 3.781 ms solve median. Stock GAP builds its graph before its timer starts, so `solve_ms` gives the comparable kernel timing boundary and `total_ms` shows MPI's end-to-end cost. [Kron 14 phase medians](results/gap_v1_mpi_phases/summary.csv)

12 of 36 new total medians differed from the archived total by more than the larger IQR. The new total includes the inserted phase barrier. [Sanity check](results/gap_v1_mpi_phases/sanity.csv) · [Secondary one-rank scaling and phase IQRs](results/gap_v1_mpi_phases/summary.csv)

## Best times and limitations

| Graph | Kernel | Stock GAP | MPI solve | MPI total | GAP / MPI (S / T) |
| --- | --- | --- | --- | --- | --- |
| Kron 14 | PageRank | 0.775 (8T) | 2.532 (4R) | 3.416 (2R) | 0.31× / 0.23× |
| Kron 14 | Components | 0.550 (8T) | 3.781 (1R) | 56.720 (1R) | 0.15× / 0.01× |
| Kron 14 | Triangles | 10.680 (8T) | 74.256 (4R) | 103.154 (4R) | 0.14× / 0.10× |
| Urand 14 | PageRank | 0.590 (8T) | 2.530 (2R) | 3.452 (2R) | 0.23× / 0.17× |
| Urand 14 | Components | 0.520 (8T) | 3.894 (1R) | 73.164 (1R) | 0.13× / 0.01× |
| Urand 14 | Triangles | 4.325 (8T) | 30.172 (1R) | 79.597 (1R) | 0.14× / 0.05× |
| Kron 16 | PageRank | 3.320 (8T) | 9.686 (4R) | 12.597 (4R) | 0.34× / 0.26× |
| Kron 16 | Components | 2.340 (8T) | 16.667 (1R) | 273.451 (1R) | 0.14× / 0.01× |
| Kron 16 | Triangles | 61.280 (8T) | 722.624 (4R) | 896.546 (4R) | 0.08× / 0.07× |
| Urand 16 | PageRank | 2.550 (8T) | 11.124 (2R) | 14.544 (2R) | 0.23× / 0.18× |
| Urand 16 | Components | 2.035 (8T) | 16.486 (1R) | 340.293 (1R) | 0.12× / 0.01× |
| Urand 16 | Triangles | 19.050 (8T) | 134.253 (1R) | 347.571 (1R) | 0.14× / 0.05× |

Table 4. Lowest median ms over GAP’s 1/2/4/8 threads and MPI’s 1/2/4 ranks. Solve and total pick the fastest rank count separately. S / T gives the two ratios.

### PageRank scheduling control

| Graph | Threads | Unmodified GAP | Equal vertices | Edge-balanced |
| --- | --- | --- | --- | --- |
| Kron 14 | 4 | 1.160 | 1.360 | 1.320 |
| Kron 14 | 8 | 0.775 | 0.885 | 0.820 |
| Urand 14 | 4 | 1.055 | 1.185 | 1.090 |
| Urand 14 | 8 | 0.590 | 0.740 | 0.695 |
| Kron 16 | 4 | 5.475 | 5.465 | 5.140 |
| Kron 16 | 8 | 3.320 | 4.010 | 3.940 |
| Urand 16 | 4 | 4.025 | 4.290 | 6.260 |
| Urand 16 | 8 | 2.550 | 3.275 | 3.310 |

Table 5. Median ms. Both modified modes use one OpenMP team for both loops.

Edge-balanced range assignment lowered the median compared with equal vertices in 14 of 16 cases. The equal-vertex control was slower than unmodified GAP in 11 of 16 cases. The control isolates edge weighting within the shared fixed-range team structure.

### Interpretation and limits

At scales 14 and 16, MPI communication can dominate short kernels. The four containers share one PC’s cores, caches and bandwidth. PageRank uses collectives per round. MPI Components propagates labels across edges and can need more rounds than GAP’s Shiloach–Vishkin. On Kron 16 at four workers, the medians were 6 MPI rounds and 3 GAP rounds. Triangle Counting pays for remote rows inside its solve.

Rank 0 initially holds the full graph. PageRank and Components retain vertex-length arrays per rank. These are scaled synthetic inputs, and compaction removes dangling vertices. The GAP Components patch inherits unsynchronized parent updates.

MPI beat stock GAP in 5 of 36 matched solve comparisons (all at one rank) and 2 using total time. Best stock GAP beat best MPI solve in 12 of 12 graph/kernel pairs. [Raw MPI trials](results/gap_v1_mpi_phases/trials.csv)

## References and reproduction

### References

1. Scott Beamer, Krste Asanović, and David A. Patterson. [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619), arXiv:1508.03619, version 4.

2. GAP Benchmark Suite authors, [GAP v1.0 reference code](https://github.com/sbeamer/gapbs/commit/e767504cd438e4e9fb53adc892af5d156556df22). The Noxans [patch](experiments/gap_v1/kernels.patch) includes separate [license attribution](experiments/gap_v1/LICENSE-GAP).

3. Jiawen Sun, Hans Vandierendonck, and Dimitrios S. Nikolopoulos. [VEBO: A Vertex- and Edge-Balanced Ordering Heuristic](https://arxiv.org/abs/1806.06576).

4. Open MPI. [Launching with SSH](https://docs.open-mpi.org/en/main/launching-apps/ssh.html) and [MPI_Allreduce](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Allreduce.3.html).

### Reproduce the experiment

Follow the [GAP v1.0 guide](GAP_V1.md) for the source archive, graph generation, compiler flags, and full run. In the existing project workspace, the commands below use the pinned archive and verified inputs on the project's four-container cluster.

```sh
sh scripts/run_gap_v1.sh gap-v1-source.tar.gz --mpi-only \
  --results results/gap_v1_mpi_phases_reproduction
```

The benchmark saves graph hashes, the verification results, each measured trial, and a summary of medians, IQRs, per-block medians, and speedup. [Input manifest](results/gap_v1/inputs.csv) · [Summary](results/gap_v1/summary.csv)

### AI assistance

OpenAI Codex assisted with implementation, benchmark automation, verification, and report preparation. Reported results come from the recorded executions.
