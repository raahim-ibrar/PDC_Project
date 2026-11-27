CS-3006 FINAL PROJECT REPORT  /  SECTION B  /  PAPER 5

# Three GAP Graph Kernels with OpenMP and MPI

Noxans | Raahim Ibrar (23i-0612), Talal Shahid (23i-0594), Ibrahim Babar (23i-0040)

Base paper: Scott Beamer, Krste Asanović, and David A. Patterson, [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619), version 4.

### Abstract

We implemented PageRank, Weakly Connected Components, and Triangle Counting in serial, OpenMP, and MPI. We evaluated our own variants, compared the OpenMP implementations against GAP’s reference executables on identical inputs, and directly modified GAP’s Shiloach–Vishkin Connected Components kernel. On the larger Kron input at eight threads, the patched GAP version took **2.020 ms** versus **5.170 ms** for the shipped schedule and **2.440 ms** for equal-vertex static scheduling in the same follow-up run.

### Problem and paper contribution

GAP defines graph kernels, input families, correctness conditions, and timing practices for comparable graph-processing experiments. PageRank assigns importance scores to vertices. Weak connectivity groups vertices joined by paths when directions are ignored. Triangle Counting counts sets of three pairwise adjacent vertices. Our scope covers these three unweighted kernels. BFS, Single-Source Shortest Paths, and Betweenness Centrality are outside the scope.

### Implementation provenance

| Source | Role in the project |
| --- | --- |
| **GAP reference** | `pr_spmv`, `cc_sv`, and `tc` were built from the pinned upstream revision for the external comparison. |
| **Noxans code** | Our serial, OpenMP, and MPI solvers, CSR input and preparation, test fixtures, correctness checks, and benchmark tools. |
| **Direct GAP adaptation** | Our patch changes how OpenMP divides the hooking loop in `cc_sv`. The hooking and path-compression rules come from GAP. |

Table 1. Attribution of source code and experimental work.

Our experiments target thread scheduling, graph preparation, and communication costs. Degree ordering and the reference algorithms are established GAP techniques. The direct scheduling patch and the distributed solver implementations are the project’s adaptations.

## Baseline and parallel design

The loader reads a vertex and arc count followed by zero-based source–destination pairs. Compressed sparse row (CSR) stores a flat neighbor array and one offset per row plus a final sentinel. PageRank keeps arc direction. Connectivity and triangles use an undirected view. Triangle Counting removes self-loops and duplicate undirected edges.

### PageRank

Each synchronous round computes a source contribution from the previous score and out-degree. A destination pulls contributions from its incoming row. Damping is 0.85, dangling mass is redistributed uniformly, and convergence uses the L1 change. A round takes O(V + E) work. OpenMP distributes destination rows and reduces the change. The internal study compares static, dynamic, guided, work-balanced, and SIMD variants. MPI ranks own contiguous destination rows, exchange the previous contributions with MPI_Allgatherv, and use MPI_Allreduce for convergence. The fused variant reduces the current error and next round’s dangling mass together.

### Weakly Connected Components

Noxans starts with one minimum-ID label per vertex. Each round reads old labels, writes new labels, and stops when no label changes. CSR preparation merges sorted incoming and outgoing rows. OpenMP parallelizes row preparation and label updates. Pointer jumping follows the best label through the old label vector. MPI exchanges updated labels and reduces the change flag. The sparse variant sends changed labels to subscribing ranks. GAP’s separately measured Shiloach–Vishkin kernel performs root hooking followed by path compression.

### Triangle Counting

For each forward edge u → v, intersect the suffix of u’s sorted forward list with v’s list. This counts each ordered triple u < v < w once. OpenMP distributes source rows. MPI ranks request the remote forward rows they need in batches and sum 64-bit counts. We tested ID and degree ordering, plus binary search when one list is at least eight times longer. Degree ordering changes the amount of intersection work, especially on graphs with hubs.

### Solver pseudocode

```text
PageRank   old scores -> gather shares -> pull next scores -> reduce error
Components old labels -> propagate minimum -> optional jump -> test change
Triangles  orient CSR -> fetch remote rows if needed -> intersect -> sum
```

The MPI launcher places one rank per container. Hybrid cases use two OpenMP threads per rank and keep MPI calls on the main thread under MPI_THREAD_FUNNELED.

## Experimental setup and correctness

We used an AMD Ryzen 9 6900HX PC with 8 physical cores and 16 logical CPUs. The WSL environment reported 7.4 GiB of RAM. The container image used Ubuntu 24.04, GCC 13.3 and Open MPI 4.1.6. The tuning and GAP comparisons used `-O3 -march=native -fopenmp`. Noxans uses C++20 and GAP uses C++11. The MPI cluster consists of four containers connected by a private bridge on this PC.

### Representative inputs

| Input | Vertices | Input arcs | Direction |
| --- | --- | --- | --- |
| Gnutella31 | 62,586 | 147,892 | Directed |
| 256 × 256 grid | 65,536 | 261,120 | Undirected |
| Noxans Kron, scale 16 | 65,536 | 1,819,502 | Undirected |
| Noxans Urand, scale 16 | 65,536 | 2,096,588 | Undirected |
| Official Kron, scale 14 | 12,553 | 425,860 | Undirected |
| Official Urand, scale 14 | 16,384 | 523,720 | Undirected |
| Official Kron, scale 16 | 46,715 | 1,819,292 | Undirected |
| Official Urand, scale 16 | 65,536 | 2,096,552 | Undirected |

Table 2. Undirected inputs store both orientations. The internal study also uses smaller Kron and Urand inputs and a 2,048-vertex path. The official comparison uses GAP-generated graphs after removing isolated vertices, with identical edge lists in both tools.

### Measurement protocol

The studies use two blocks of eight measured trials with one warm-up per block. Graph loading and verification are outside the timed region. Noxans includes per-trial graph conversion, partition setup, and MPI communication and reports the slowest rank. Timing uses medians, with interquartile ranges in the CSVs. The internal tuning and expansion cover 322 configurations and 5,152 trials, with up to eight threads and four MPI ranks. Official head-to-head runs use one and four threads. The GAP patch uses one, two, four, and eight threads.

### Correctness checks

The four-rank smoke test runs on four distinct container hostnames and produces an MPI reduction sum of 10. PageRank is checked against the serial score vector and an independent push residual. Union-find checks component labels. Tiny triangle fixtures use exhaustive enumeration, while larger inputs use a serial reference. The shared fixture returns three components and two triangles. Every Triangle Counting variant on Gnutella31 matched SNAP’s 2,024 triangles. Both tools independently verified the official inputs and agreed on component and triangle counts and PageRank iteration counts.

## Noxans scaling and optimization results

Table 3 uses one graph and a fixed algorithm variant per kernel across worker counts. For Connected Components and Triangle Counting, the serial baseline uses the same CSR preparation as the parallel versions. Triangle Counting uses vertex-ID order in this table.

| Kernel | Serial | OMP 2 | OMP 4 | OMP 8 | MPI 1 | MPI 2 | MPI 4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PageRank | 90.70 | 46.30 | 23.70 | 16.61 | 97.00 | 57.86 | 48.52 |
| Components | 32.21 | 21.39 | 15.08 | 13.97 | 32.25 | 28.11 | 28.01 |
| Triangles | 896.64 | 448.36 | 239.00 | 145.00 | 887.34 | 831.14 | 595.37 |

Table 3. Median milliseconds on Noxans’s 65,536-vertex Kron input. OMP columns give thread counts. MPI columns give ranks.

| Kernel | OMP 4 speedup | OMP efficiency | MPI 4 speedup | MPI efficiency |
| --- | --- | --- | --- | --- |
| PageRank | 3.83× | 95.7% | 1.87× | 46.7% |
| Components | 2.14× | 53.4% | 1.15× | 28.7% |
| Triangles | 3.75× | 93.8% | 1.51× | 37.7% |

Table 4. Speedup = serial median / parallel median. Efficiency = speedup / worker count.

### What changed performance

**PageRank.** Fusing the MPI reductions lowered the four-rank larger-Kron median from 50.93 to 48.52 ms. Larger Urand was effectively tied. The global contribution exchange still occurs each round. SIMD was slower than the same scalar dynamic schedule in our smaller tuning sweep.

**Components.** On the grid, pointer jumping reduced convergence from 511 rounds to 10. At four ranks, median time fell from 239.66 to 8.72 ms. The change was much smaller on short-diameter synthetic inputs.

**Triangles.** With four OpenMP threads and the same fast CSR preparation, degree ordering cut larger Kron from 239.00 to 132.94 ms. On larger Urand it increased the median from 49.09 to 61.31 ms. The ordering cost is included in both results.

## Comparison with the official GAP code

We built the authors’ unmodified `pr_spmv`, `cc_sv`, and `tc` from commit `941462c`. Both programs ran on the same host and loaded identical graph edges. The comparison matches PageRank damping (0.85), maximum iterations (1,000), and convergence tolerance (1e-4). GAP uses single-precision scores. Noxans uses double precision. Both independently passed verification and took nine PageRank rounds on Kron and six on Urand.

### Four-thread medians

| Graph by generator size | PageRank<br>GAP / Noxans | Components<br>GAP / Noxans | Triangles<br>GAP / ID / degree |
| --- | --- | --- | --- |
| Kron 16,384 | 4.88 / 1.10 | 2.08 / 2.66 | 15.04 / 32.01 / 21.39 |
| Urand 16,384 | 3.31 / 0.74 | 1.46 / 2.89 | 8.16 / 11.58 / 12.76 |
| Kron 65,536 | 7.39 / 4.84 | 3.32 / 14.75 | 95.22 / 244.08 / 125.57 |
| Urand 65,536 | 5.02 / 4.56 | 1.88 / 19.21 | 35.80 / 49.89 / 61.06 |

Table 5. Milliseconds. The format lists GAP first. The Noxans Triangle Counting columns show both orderings. Actual active vertex counts appear on page 3.

### Interpretation

**PageRank.** Noxans had lower four-thread medians on the four inputs. GAP’s update loop uses 16,384-vertex dynamic chunks, leaving one chunk on each smaller graph. The larger Urand difference was small relative to trial variation. Differences in precision and implementation prevent attributing the full gap to scheduling.

**Components.** GAP’s Shiloach–Vishkin implementation was faster on the four shared inputs. It hooks roots and compresses chains. Noxans uses label propagation and includes undirected CSR preparation in the timer, while GAP starts with its loaded undirected graph.

**Triangles.** GAP had lower four-thread medians throughout. GAP operates on sorted adjacency and conditionally relabels vertices by degree in its timed kernel. The Noxans timer includes preparing the undirected and forward rows. The medians combine preparation and solving, so they do not assign separate costs to the two stages.

### Verification and coverage

The external comparison covers 56 configurations and 896 measured trials at one and four threads. All 24 cross-checks passed. Both solvers agreed on the number of components and triangles, including **14 components** and **15,656,307 triangles** on the larger official Kron input. [Method and all timings](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/GAP_COMPARISON.md)

## Direct adaptation of GAP Connected Components

The patch changes one part of GAP’s Shiloach–Vishkin kernel, the OpenMP schedule for the hooking loop. Instead of handing out 16,384-vertex chunks, it assigns contiguous ranges whose estimated work is roughly equal. It binary-searches the prefix **v + CSR_offset[v]** at each target. Counting both vertices and arcs assigns work to isolated vertices as well. The boundaries are built once per timed trial using the actual team size and reused every round. GAP’s hooking and path compression are retained.

### Larger Kron with eight OpenMP threads

| Hooking-loop schedule | Median ms | IQR ms | Speedup over GAP |
| --- | --- | --- | --- |
| Shipped GAP, dynamic 16,384 | 5.170 | 0.627 | 1.00× |
| Equal-vertex, plain static | 2.440 | 0.085 | 2.12× |
| Noxans edge-balanced patch | 2.020 | 0.052 | 2.56× |

Table 6. Medians from the same three-way control run. The separate two-way run measured 4.890 ms for shipped GAP and 2.080 ms for the edge-balanced patch.

### What the control isolates

Plain static scheduling recovered most of the gain by dividing the loop among more workers. Weighting the ranges by edges reduced the larger-Kron eight-thread median by a further **17%** relative to static. Across the eight control cases, edge balancing lowered the pooled median relative to static in six cases and won both blocks in five. The larger Kron comparison at four threads varied between runs. All **896 timed trials** across the two patch experiments passed GAP’s independent component verifier. [Patch and raw results](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/GAP_CC_SCHEDULE.md)

### Conclusion and limitations

The direct patch demonstrates an improvement to the authors’ kernel under the tested eight-thread conditions. The distributed solvers demonstrate how three different kernels exchange data across ranks. Within Noxans, fast CSR construction, pointer jumping on long paths, and degree ordering on skewed graphs gave the clearest gains.

The comparisons use scaled inputs on one physical host. MPI measurements include container communication and rank-zero setup. Full-sized GAP runs, physical multi-host scaling, and separate communication-stage timings remain unmeasured. The scheduling patch inherits GAP’s unsynchronized parent updates. Verification supports the observed results on these inputs. It does not establish race freedom.

## References and reproduction

### References

1. Scott Beamer, Krste Asanović, and David A. Patterson. [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619), arXiv:1508.03619, version 4.

2. GAP Benchmark Suite, [reference source at commit 941462c](https://github.com/sbeamer/gapbs/tree/941462c7c42e786e4e006a9211b0576ef78d23f7). The separate Noxans patch retains the [GAP license](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/experiments/gap_cc/LICENSE-GAP).

3. Jiawen Sun, Hans Vandierendonck, and Dimitrios S. Nikolopoulos. [VEBO: A Vertex- and Edge-Balanced Ordering Heuristic](https://arxiv.org/abs/1806.06576).

4. Stanford Network Analysis Project. [Gnutella31, August 31, 2002](https://snap.stanford.edu/data/p2p-Gnutella31.html).

5. Open MPI. [Launching with SSH](https://docs.open-mpi.org/en/main/launching-apps/ssh.html) and [MPI_Allreduce](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Allreduce.3.html).

### Source, scripts, and data

The code used for the reported experiments is available at [Noxans commit bb03922](https://github.com/raahim-ibrar/PDC_Project/tree/bb039227dab7754a745c7fa99c5acc9d0ca2a574). The [cluster guide](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/cluster/README.md) gives the build, MPI smoke test, and verification commands. The [optimization study](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/OPTIMIZATION_STUDY.md), [official comparison](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/GAP_COMPARISON.md), and [schedule patch](https://github.com/raahim-ibrar/PDC_Project/blob/syllabus-tuning/GAP_CC_SCHEDULE.md) link their input manifests, summaries, and raw trials.

```sh
docker compose -f cluster/compose.yaml build node1
docker compose -f cluster/compose.yaml up -d --no-build --wait
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4
python3 scripts/benchmark_cluster.py --verify-only
```

The larger synthetic graphs are generated by the repository scripts. The archive of each study gives its generation settings and timing protocol. Verification and reproduction use the same kernel executables described in the report.

### AI assistance

OpenAI Codex assisted with implementation, benchmark automation, verification, and report preparation. All reported timings and correctness checks come from recorded executions.
