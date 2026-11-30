CS-3006 FINAL PROJECT REPORT  /  SECTION B  /  PAPER 5

# Optimizing the GAP Reference Kernels

Team Noxans | Raahim Ibrar (23i-0612), Talal Shahid (23i-0594), Ibrahim Babar (23i-0040)

Scott Beamer, Krste Asanović, and David A. Patterson, [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619), version 4.

### Abstract

We optimized PageRank, Weakly Connected Components, and Triangle Counting directly in GAP v1.0, the release cited by the paper. We compared each patch with the unmodified OpenMP kernel under matched conditions on four GAP-generated graphs. PageRank reached **1.17×** on Kron 14 at 2 threads (2.365 to 2.025 ms). Components reached **1.06×** on Kron 16 at 2 threads (6.255 to 5.880 ms). Triangles reached **1.14×** on Urand 16 at 4 threads (43.785 to 38.515 ms). We also implemented and measured all three kernels with MPI on four containers.

### Graph problems and scope

GAP supplies graph problems, input families, reference code, and verification rules so different systems can be compared. PageRank assigns an importance score to every vertex. Weakly Connected Components groups vertices that are joined by paths with edge directions ignored. Triangle Counting counts sets of three pairwise adjacent vertices. We study these three kernels using unweighted inputs and scaled Kron and Urand graphs. The other GAP kernels are breadth-first search, single-source shortest paths, and betweenness centrality.

### Implementation and attribution

| Source | Role in the project |
| --- | --- |
| GAP v1.0 | Author-provided CSR, input and timed harness, kernels, and verifiers. |
| Noxans OpenMP patch | Work-balanced PageRank and Connected Components and adaptive Triangle Counting. |
| Noxans MPI | Distributed adjacency, rank-to-rank communication, and separate timing and verification. |

The public repository includes the source patch, the pinned baseline identity, and the trial data. The independent serial solvers serve as references for correctness. [Study and reproduction commands](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/GAP_V1.md)

## Direct changes to GAP v1.0

### PageRank

In each synchronous iteration, GAP first snapshots every vertex's outgoing contribution. It then accumulates contributions from each destination's incoming neighbors and applies damping. v1.0 uses dynamic chunks of 64 destination rows. We use one OpenMP team for both loops in each iteration, with a barrier after the contribution snapshot. The pull loop uses contiguous ranges balanced by incoming arcs. An equal-vertex control uses the same team structure to isolate the effect of weighting the ranges.

### Weakly Connected Components

GAP's Shiloach-Vishkin algorithm repeatedly hooks larger component roots to smaller labels and shortens parent chains. We replace its default OpenMP loop assignment for hooking with contiguous ranges balanced by outgoing arcs. Hooking and compression follow the upstream rules. The checks verify both that each component is connected and that each edge joins vertices carrying the same label.

### Triangle Counting

GAP intersects sorted neighbor lists and counts each triangle once under u > v > w. We cache each row's count of neighbors with smaller IDs. For a candidate edge (u, v), both eligible prefixes end before v. We search the longer prefix from a moving cursor if it is at least eight times longer. GAP's merge handles other pairs. GAP's existing degree-relabeling heuristic is retained.

### Work and setup cost

PageRank performs O(V + E) work per round. The Connected Components hooking phase scans all outgoing arcs per round, and path-compression work depends on the parent chains. Both scheduling patches build ranges once per call in O(T log V) boundary-search work for T threads. Each cut uses the CSR prefix v + offset[v], which assigns work even to isolates. Triangle Counting adds one prefix lookup per row and a temporary O(V) array. Its search path targets pairs with very unequal prefix lengths.

```text
PR  snapshot contributions -> pull ranges -> reduce error
CC  hook roots over ranges -> compress paths -> repeat on change
TC  choose eligible prefixes -> merge or search -> sum counts
```

## Experimental setup and validation

### Inputs and platform

GAP's converter at [commit 941462c](https://github.com/sbeamer/gapbs/tree/941462c7c42e786e4e006a9211b0576ef78d23f7) generated Kron and Urand at scales 14 and 16. The v1.0 generator gives slightly different edge sets for three of the four graphs, so the inputs come from this later revision while both measured builds are v1.0. Kron has a skewed degree distribution and Urand is more uniform. We reused the checksum-verified edge lists, compacted to remove isolated vertices. Both GAP variants and MPI loaded identical edges.

| Graph | Active vertices | Stored arcs | Components | Triangles |
| --- | --- | --- | --- | --- |
| Kron 14 | 12,553 | 425,860 | 6 | 2,862,425 |
| Urand 14 | 16,384 | 523,720 | 1 | 5,356 |
| Kron 16 | 46,715 | 1,819,292 | 14 | 15,656,307 |
| Urand 16 | 65,536 | 2,096,552 | 1 | 5,364 |

Table 1. Each undirected edge is stored in both directions. The scale is the generator input.

An AMD Ryzen 9 6900HX PC with eight physical cores hosted four Ubuntu 24.04 containers inside WSL with 7.4 GiB available to the guest. We used GCC 13.3, Open MPI 4.1.6, and -O3 -march=native -fopenmp. Both GAP builds used C++11. The MPI implementations used C++20 and one thread per rank.

### Measurements and correctness

OpenMP uses 1, 2, 4, and 8 threads with fixed-size teams pinned to cores. MPI uses 1, 2, and 4 ranks. Each configuration uses two blocks of eight trials with one discarded warm-up per block. The OpenMP variant order and MPI rank-count order reverse in the second blocks. GAP's timer includes patch setup and excludes graph loading and verification. The matrix contains 148 configurations and 2,368 measured trials.

GAP's original verifier passed for all three kernels, builds, and thread counts, including the PageRank control. The 3-cycle produced one component and one triangle. A skewed fixture with isolates produced six components and two triangles. The timed Connected Components runs were also verified. All MPI trials use independent project verifiers. Component and triangle counts were exact. PageRank used 0.85 damping, a 1,000-iteration cap, and a residual below 1e-4 in both tools. The GAP schedules also matched iteration counts. [Verification data](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/results/gap_v1/verification.csv)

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

Table 2. Median milliseconds, GAP → patched (speedup). The full 1- to 8-thread comparison and IQRs are in the [summary CSV](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/results/gap_v1/summary.csv). The abstract's PageRank and Components results are two-thread cases, so they appear in the CSV and the [GAP v1.0 study](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/GAP_V1.md) rather than in this table.

### Repeatability and regressions

**PageRank.** The patched median was lower in 7 of 16 cases, with a lower median in both blocks in 6. The lowest speedup was 0.64× on Urand 16 at 4 threads (4.025 to 6.260 ms).

**Components.** The patched median was lower in 8 of 16 cases, with a lower median in both blocks in 5. The lowest speedup was 0.92× on Urand 14 at 4 threads (0.850 to 0.925 ms).

**Triangles.** The patched median was lower in 14 of 16 cases, with a lower median in both blocks in 11. The lowest speedup was 0.97× on Kron 14 at 4 threads (16.310 to 16.805 ms).

**Trial variation.** A lower median does not always mean a clear difference. The patched median beat unmodified GAP by more than the larger of the two IQRs in 4 of 16 PageRank cases, 1 of 16 Components cases, and 5 of 16 Triangles cases. All three results in the abstract clear this margin. The PageRank low point is less certain: its patched IQR was 1.955 ms on a 6.260 ms median.

The stock v1.0 PageRank loop already offers many 64-vertex chunks, so it can keep multiple threads busy even on the smaller graphs. The equal-vertex control was slower than unmodified GAP in 11 of 16 cases, and the patch was slower on all four graphs at 8 threads. Most PageRank regressions therefore come from replacing dynamic chunks with fixed contiguous ranges, not from the edge weighting. Connected Components edge counts estimate scanning work, while the number of successful hooks and convergence rounds can vary with thread ordering. Triangle Counting saves scans on skewed pairs but still pays for prefix preparation and checks on every graph.

## Distributed implementations with MPI

Each rank owns contiguous CSR rows. PageRank exchanges contributions using MPI_Allgatherv and combines convergence and dangling-mass reductions. Connected Components exchanges changed labels only with ranks that subscribed to them. Triangle Counting requests remote forward rows in batches, then sums local triangle counts with a reduction.

| Graph | Kernel | GAP 4T | MPI 1R | MPI 2R | MPI 4R | Speedup / eff. |
| --- | --- | --- | --- | --- | --- | --- |
| Kron 14 | PageRank | 1.160 | 4.171 | 3.725 | 3.983 | 1.05× / 26% |
| Kron 14 | Components | 0.785 | 53.048 | 67.226 | 62.345 | 0.85× / 21% |
| Kron 14 | Triangles | 16.310 | 173.199 | 166.369 | 118.631 | 1.46× / 36% |
| Urand 14 | PageRank | 1.055 | 3.015 | 3.235 | 3.859 | 0.78× / 20% |
| Urand 14 | Components | 0.850 | 68.683 | 78.157 | 79.142 | 0.87× / 22% |
| Urand 14 | Triangles | 8.240 | 77.292 | 81.782 | 73.891 | 1.05× / 26% |
| Kron 16 | PageRank | 5.475 | 21.221 | 13.852 | 11.742 | 1.81× / 45% |
| Kron 16 | Components | 4.095 | 263.476 | 286.757 | 289.454 | 0.91× / 23% |
| Kron 16 | Triangles | 103.360 | 1188.372 | 1114.393 | 819.159 | 1.45× / 36% |
| Urand 16 | PageRank | 4.025 | 16.127 | 12.861 | 15.901 | 1.01× / 25% |
| Urand 16 | Components | 2.990 | 324.248 | 357.995 | 362.961 | 0.89× / 22% |
| Urand 16 | Triangles | 43.785 | 347.624 | 378.221 | 352.493 | 0.99× / 25% |

Table 3. Median ms. T denotes threads and R denotes ranks. The final column measures scaling from 1 to 4 MPI ranks and divides speedup by 4 for efficiency. The GAP column gives the paper's implementation on the same edges.

### Timing boundaries

The MPI trials time preparation, partitioning, distribution, computation, and communication and report the slowest rank. GAP starts with a graph loaded into CSR. The two elapsed-time columns therefore capture different setup boundaries. The Components column also compares different algorithms. The MPI solver moves minimum labels one edge per round, while GAP uses Shiloach–Vishkin hooking with path compression. The GAP column gives context rather than a like-for-like baseline. MPI ranks use separate containers on one host, where processor cores, caches, and memory bandwidth are shared.

Four ranks lowered the median relative to one rank in 6 of 12 cases. Each PageRank round exchanges contributions, and Connected Components needs label exchanges until convergence. Triangle Counting trades communication for access to remote adjacency rows. These costs matter when the graph is small or the local work is uneven.

## Controls, limitations, and conclusions

### Isolating the PageRank change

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

Table 4. Median milliseconds. The equal-vertex case uses the patch's OpenMP team structure and divides the pull loop by vertex counts.

Edge-balanced range assignment lowered the median compared with equal vertices in 14 of 16 cases. The comparison with unmodified GAP also captures the effect of reducing the number of parallel regions and replacing dynamic chunk assignment.

On Kron 16, scaling within the patched code from 1 to 8 threads gave PageRank 5.23× (65%), Components 4.19× (52%), Triangles 6.56× (82%). The percentages divide scaling speedup by 8.

### Limitations

These experiments use smaller synthetic graphs and a single physical machine. PageRank's graph compaction removes dangling vertices. GAP's timed PageRank and Components calls include their original progress output. The Connected Components patch retains upstream unsynchronized parent and convergence accesses. The observed valid outputs on these test graphs do not establish race freedom. The MPI design does not reduce per-rank memory. Rank 0 reads and prepares the whole graph before distributing it, and every rank keeps vertex-length arrays for PageRank contributions and component labels. Graphs larger than one machine's memory would need distributed input and partitioned vertex state.

### Conclusion

The direct comparisons use the paper's release as the denominator for OpenMP speedup. The MPI experiments measure the performance of distributing the same graph workloads. The recorded medians, trial blocks, and verifiers support the improvements and regressions reported for this configuration. [Raw measured trials](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/results/gap_v1/trials.csv)

## References and reproduction

### References

1. Scott Beamer, Krste Asanović, and David A. Patterson. [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619), arXiv:1508.03619, version 4.

2. GAP Benchmark Suite authors, [GAP v1.0 reference code](https://github.com/sbeamer/gapbs/commit/e767504cd438e4e9fb53adc892af5d156556df22). The Noxans [patch](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/experiments/gap_v1/kernels.patch) includes separate [license attribution](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/experiments/gap_v1/LICENSE-GAP).

3. Jiawen Sun, Hans Vandierendonck, and Dimitrios S. Nikolopoulos. [VEBO: A Vertex- and Edge-Balanced Ordering Heuristic](https://arxiv.org/abs/1806.06576).

4. Open MPI. [Launching with SSH](https://docs.open-mpi.org/en/main/launching-apps/ssh.html) and [MPI_Allreduce](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Allreduce.3.html).

### Reproduce the experiment

Follow the [GAP v1.0 guide](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/GAP_V1.md) for the source archive, graph generation, compiler flags, and full run. In the existing project workspace, the commands below use the pinned archive and verified inputs on the project's four-container cluster.

```sh
sh scripts/run_gap_v1.sh gap-v1-source.tar.gz --verify-only
sh scripts/run_gap_v1.sh gap-v1-source.tar.gz \
  --results results/gap_v1_reproduction
```

The benchmark saves graph hashes, the verification results, each measured trial, and a summary of medians, IQRs, per-block medians, and speedup. [Input manifest](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/results/gap_v1/inputs.csv) · [Summary](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/results/gap_v1/summary.csv)

### AI assistance

OpenAI Codex assisted with implementation, benchmark automation, verification, and report preparation. Reported results come from the recorded executions.
