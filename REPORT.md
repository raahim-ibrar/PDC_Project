CS-3006 FINAL PROJECT REPORT  /  SECTION B  /  PAPER 5

# Hybrid MPI+OpenMP Graph Kernels against the GAP Baseline

Team Noxans | Raahim Ibrar (23i-0612), Talal Shahid (23i-0594), Ibrahim Babar (23i-0040)

Base paper: Scott Beamer, Krste Asanović, and David A. Patterson, [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619), version 4.

### Abstract

We implement PageRank, Weakly Connected Components, and Triangle Counting as hybrid MPI+OpenMP programs: MPI ranks own contiguous CSR rows and an OpenMP team inside each rank processes them, with all communication on the main thread. Unmodified GAP v1.0, the release cited by the paper, is the baseline throughout. At equal cores, two ranks of two threads solved faster than four single-threaded ranks for PageRank (1.18–2.01×) and Triangles (1.10–1.55×); Components, which is bound by label exchange, ranged 0.81–1.02×. Adding threads beat the one-thread run at the same rank count in 45 of 48 configurations, but the hybrids beat stock GAP at equal workers in only 5 of 48, all at one rank. As a secondary contribution we patched GAP's own OpenMP kernels; the revised PageRank patch raised its geometric-mean speedup from 0.948 to 1.010.

### 1. Problem and paper

GAP defines graph kernels, input generators, reference code, and verification rules so that graph-processing systems can be compared fairly. PageRank scores vertex importance by repeated pulls from in-neighbors. Components groups vertices joined by paths, ignoring direction. Triangle Counting counts sets of three mutually adjacent vertices. We study these three kernels on GAP's Kron (skewed degrees) and Urand (uniform) generators. BFS, SSSP, and betweenness centrality are out of scope.

### 2. Baseline: stock GAP v1.0

We build GAP v1.0 ([e767504](https://github.com/sbeamer/gapbs/commit/e767504cd438e4e9fb53adc892af5d156556df22)) unmodified with -O3 -march=native -fopenmp and use its own timer and verifiers. Inputs come from GAP's converter at commit 941462c, compacted to remove isolated vertices; GAP and our programs read the same checksum-verified edge lists. Graphs are undirected and unweighted, stored as compressed sparse row (CSR): one offset array and one flat neighbor array, with every edge stored in both directions.

| Graph | Active vertices | Stored arcs | Components | Triangles |
| --- | ---: | ---: | ---: | ---: |
| Kron 14 | 12,553 | 425,860 | 6 | 2,862,425 |
| Urand 14 | 16,384 | 523,720 | 1 | 5,356 |
| Kron 16 | 46,715 | 1,819,292 | 14 | 15,656,307 |
| Urand 16 | 65,536 | 2,096,552 | 1 | 5,364 |

Table 1. Inputs at generator scales 14 and 16. Counts are GAP-verified and match our independent serial solvers. [Input manifest](results/gap_v1/inputs.csv)

## 3. Hybrid MPI+OpenMP design (main contribution)

**Ownership.** Following the instructor's proposal-defense feedback to combine MPI and OpenMP, all three kernels are hybrid. Rank 0 reads the graph and scatters contiguous blocks of CSR rows, so rank r owns vertices [b_r, b_(r+1)) and their adjacency rows. Neighbor IDs stay global. Inside a rank, an OpenMP team whose size follows OMP_NUM_THREADS processes the owned rows. We write a configuration as R×T (ranks × threads per rank). The R×1 point of the sweep is the same distributed algorithm with one thread per rank (mpi-fused, mpi-sparse, mpi-adaptive), and it is the reference the threads are measured against.

```text
rank r:  rows [b_r, b_r+1)   --  OpenMP team (T threads) works on these rows
         main thread only:   MPI_Allgatherv / Alltoallv / Allreduce / Reduce
round:   [parallel compute on owned rows] -> barrier -> [main thread: MPI exchange]
```

**Funneled MPI.** Hybrid backends initialise MPI with MPI_THREAD_FUNNELED and check the provided level. Every MPI call is made by the main thread outside any parallel region, after the region's implicit barrier, so threads never communicate.

### What the threads do in each kernel

**PageRank (mpi-fused-hybrid).** Each round, the main thread gathers every rank's outgoing contributions with MPI_Allgatherv. The team then pulls new scores for the owned rows (static schedule) with a reduction on the L1 change and the next dangling mass; one fused MPI_Allreduce sends both sums, so every rank stops on the same round.

**Triangles (mpi-adaptive-hybrid).** The main thread first fetches the remote forward rows that local rows need (two MPI_Alltoallv exchanges). The team then counts the owned rows with schedule(dynamic, 64), because row cost varies with degree, and a reduction on the count. MPI_Reduce sums the per-rank counts on rank 0.

**Components (mpi-sparse-hybrid).** Label propagation keeps two arrays. Threads only read `labels`, the previous round's labels, and each thread writes only its own entries of `next_local_labels`, so no element is written by two threads and no atomics are needed. Each thread also appends the vertices it changed to a private list. After the region, the main thread merges the lists, sends each changed (vertex, label) pair only to the ranks that subscribed to it, publishes the new local labels, and applies the received ones. Because the update reads only the previous round, the hybrid takes exactly as many rounds as pure mpi-sparse, which we confirmed (Section 5).

```text
parallel for (dynamic):  next[i] = min(labels[v], labels[neighbors of v])
                          if next[i] != labels[v]: changed[thread].push(i)
main thread:  merge changed lists -> Allreduce(any change?) -> Alltoallv(updates)
```

Thread counts were removed from the code: the earlier PageRank hybrid hard-coded two threads. The pre-existing mpi-degree-hybrid triangle variant keeps its two threads so its archived results remain reproducible. [Hybrid source](PDC_Project/distributed.hpp)

## 4. Direct optimizations to GAP (secondary)

Each patch edits GAP v1.0's own kernels and is compared with the unmodified kernel built from the same release with the same flags. [Patch](experiments/gap_v1/kernels.patch)

**Components.** The Shiloach–Vishkin hooking loop gets contiguous ranges balanced by vertices plus outgoing arcs (binary search on v + offset[v]); the hooking logic is unchanged.

**Triangles.** Each row's count of lower-ID neighbors is cached. If one eligible prefix is at least eight times longer, the shorter one's entries are binary-searched in it; otherwise GAP's merge runs.

**PageRank, v1 → v2.** Version 1 gave each thread one contiguous range balanced by vertices plus incoming arcs, inside one team per round with a barrier after the contribution snapshot. It regressed at 4–8 threads: geometric mean 0.948, worst 0.64×. Our hypothesis was that one static range per thread lost the dynamic balancing GAP gets from schedule(dynamic, 64). Version 2 builds K ranges per thread with the same search and hands them out with schedule(dynamic, 1). We fixed K = 4 from a pilot of K = 4 and 8 on Kron 16 and Urand 16 at 4 and 8 threads, before the full run; K = 4 had the lower median in 3 of the 4 pilot cells. [Pilot trials](results/gap_v1_pr_overdecomp/pilot_k.csv)

| Graph | v1 1T | v1 2T | v1 4T | v1 8T | v2 1T | v2 2T | v2 4T | v2 8T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kron 14 | 0.99× | 1.17× | 0.88× | 0.95× | 1.02× | 1.01× | 0.97× | 0.95× |
| Urand 14 | 1.01× | 0.98× | 0.97× | 0.85× | 1.01× | 1.03× | 1.07× | 0.88× |
| Kron 16 | 1.01× | 1.06× | 1.07× | 0.84× | 1.01× | 1.39× | 0.93× | 1.01× |
| Urand 16 | 1.05× | 1.09× | 0.64× | 0.77× | 0.97× | 1.02× | 1.12× | 0.86× |

Table 2. Stock GAP median ÷ patched median at the same thread count. v1 is from the archived session; v2 was measured against stock GAP re-run in the same session. [v1 summary](results/gap_v1/summary.csv) · [v2 summary](results/gap_v1_pr_overdecomp/summary.csv)

Version 2 reached a geometric mean of 1.010 (worst 0.86×) and beat v1 in 7 of 8 cells at 4 and 8 threads. It still failed our stricter acceptance rule of no configuration below 0.90×: Urand 14 at 8T (0.88×) and Urand 16 at 8T (0.86×) remain below it. Urand at 8 threads still trails GAP's fine dynamic chunks.

### Profiling stock GAP: hotspots and Roofline

We profiled stock GAP at 8 threads with Linux perf 6.8 (sampling plus hardware counters; subtracting a one-trial run isolates the kernel) on Kron and Urand at scales 16 and 18. Per iteration, PageRank and one Shiloach–Vishkin round are O(n + m); ordered triangle counting is O(m^1.5) with degree ordering.

| Kernel | Hot line | Samples | libgomp | IPC | Cache miss s16 → s18 |
| --- | --- | ---: | ---: | ---: | ---: |
| PageRank | pr.cc:49 contribution gather | 55–62% | 7–9% | 0.67–0.93 | 3–4 → 23–47% |
| Components | cc.cc:55 hooking root check | 48–52% | 18–22% | 0.58–0.74 | 5–6 → 21–42% |
| Triangles | tc.cc:55–61 row merge | 46–53% | 4–8% | 0.36–1.19 | 31–46 → 33–46% |

Table 3. Share of perf samples at the hot line(s), in libgomp, and kernel-only IPC and cache-miss rate. Triangles counts its two hottest lines. [Profile](results/gap_v1_profile/hotspots.csv) · [counters](results/gap_v1_profile/counters.csv)

**Roofline.** PageRank does m + 5n flops on at least 8m + 32n bytes per iteration, 0.13 flop/byte, far below the ridge point of about 26 (8 cores × 32 single-precision flops per cycle at 2.9 GHz ÷ 28.7 GB/s STREAM triad): it is memory-bound, with a DRAM roof of 3.7 GFLOP/s. At scale 16 its 8–9 MiB working set fits the 16 MiB L3 and GAP reaches 5.1–5.7 GFLOP/s, above that roof; at scale 18 (32–36 MiB) it drops to 4.1–4.6. Components spends a fifth of its samples in libgomp (two barrier-ended loops per round), matching its Karp–Flatt serial fraction of 0.07–0.14 at 8 threads (other kernels at most 0.05). [Roofline](results/gap_v1_profile/roofline.csv)

## 5. Correctness

**Hand-checked fixtures.** The directed cycle 0 → 1 → 2 → 0 gives every vertex the same in-share, so each PageRank is 1/3; symmetrized it is one component and one triangle. The triangles fixture has undirected edges 0–1, 0–2, 0–3, 1–2, 1–3, 4–5 and isolated vertex 6, so the components are {0,1,2,3}, {4,5}, {6} and the triangles are {0,1,2} and {0,1,3}.

| Fixture | Expected | Stock GAP 8T | Ours 4×1 | Ours 4×2 |
| --- | --- | --- | --- | --- |
| Cycle PageRank | 1/3 each | Verifier PASS | Residual 0 | Residual 0 |
| Cycle Components | 1 | 1 | 1 | 1 |
| Triangles fixture CC | 3 | – | 3 | 3 |
| Triangles fixture TC | 2 | – | 2 | 2 |

Table 4. GAP runs the cycle; our programs run both fixtures. [Cycle](data/cycle.txt) · [Triangles](data/triangles.txt)

**All backends.** The fixture suite runs every serial, OpenMP, MPI, and hybrid backend; the hybrids run at 1, 2, and 4 ranks with 1 and 2 threads each, and all pass. Every kernel checks its answer on rank 0 against an independent serial solver: exact labels for Components and the exact count for Triangles; for PageRank the runners require a residual below 1e-4. On the four GAP inputs, all 48 hybrid configurations, all 148 configurations of the original GAP study, and all 48 of the PageRank v2 re-run passed GAP's or our verifier, and every timed hybrid trial is verified.

**Components stability.** We ran the hybrid at 4 ranks × 2 threads five times per graph, 105 verified solves per graph (420 in total). Every solve was correct and the round count never changed (Kron 14: 6, Urand 14: 5, Kron 16: 6, Urand 16: 5), identical to pure mpi-sparse at four ranks. [Hybrid verification](results/gap_v1_hybrid/verification.csv) · [Stability](results/gap_v1_hybrid/cc_stability.csv)

### 6. Setup, method and cost models

**Setup.** Ryzen 9 6900HX (8 cores, 16 threads), 16 GiB, WSL 2 with four Ubuntu 24.04 Docker containers (7.35 GiB), one rank each; GCC 13.3, Open MPI 4.1.6, -O3 -march=native -fopenmp. Two blocks of eight trials after a discarded warm-up, order reversed in block 2 (medians, IQRs); setup and solve are timed separately, each the maximum over ranks; GAP's timer excludes loading. PageRank v2 re-ran stock GAP (15 of 16 medians within the larger IQR); the rest use archived GAP. [Trials](results/gap_v1_hybrid/trials.csv) · [R×1](results/gap_v1_mpi_phases/trials.csv)

**Communication model.** With R vertex blocks, PageRank sends 8n(R − 1) bytes per iteration; Components 4S to subscribe, then 8 bytes per changed vertex per subscriber each round (≤ 8S), with S ≈ n(R − 1) remote row entries on Urand (0.86n–2.2n on Kron); Triangles 4Q + 4(Q + L) once for Q requested rows of total length L. From R = 2 to 4 bytes grow 3.0×, 2.5–3.0× and 3.3–3.4× while compute per rank halves. Our mpiP-style PMPI profiler measured exactly these bytes in all 48 runs.

| Kernel | MB per solve s16, R = 2 → 4 | MPI share 4×1 | MPI share 4×2 | Largest solve call |
| --- | ---: | ---: | ---: | --- |
| PageRank | 3.1–3.4 → 9.4–10.1 | 45–68% | 59–77% | Allgatherv |
| Components | 1.0–2.1 → 2.5–6.3 | 15–23% | 12–26% | Alltoall counts (wait) |
| Triangles | 1.1–1.3 → 3.6–4.4 | 2–13% | 3–22% | Alltoall counts (wait) |

Table 5. Modelled (= measured) bytes; mean rank MPI time ÷ solve time over the four inputs. [Model](results/gap_v1_model/volume.csv) · [MPI profile](results/gap_v1_mpi_profile/summary.csv)

**Amdahl bound.** Rank 0 converts the graph alone; the others wait in the first broadcast for 98–99% of Components and Triangles setup. With f the one-rank setup share, speedup at p workers is at most 1/(f + (1 − f)/p). Components (f = 0.92–0.95) can never pass 1/f = 1.05–1.08× and reached 0.93–0.96× at 8 workers; Triangles reached 61–86% of its 8-worker bound, PageRank only 16–52%: its Allgatherv, not setup, limits it. No multi-rank point exceeds its bound. [Amdahl](results/gap_v1_model/amdahl.csv)

## 7. Results

### a. Equal cores: threads inside ranks against more ranks

| Kernel | Graph | 4×1 | 2×2 | 4×1 ÷ 2×2 | 2×1 | 1×2 | 2×1 ÷ 1×2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PageRank | Kron 14 | 2.532 | 2.155 | 1.18× | 2.727 | 2.180 | 1.25× |
| PageRank | Urand 14 | 3.192 | 2.026 | 1.58× | 2.530 | 1.710 | 1.48× |
| PageRank | Kron 16 | 9.686 | 6.705 | 1.44× | 11.848 | 10.011 | 1.18× |
| PageRank | Urand 16 | 11.166 | 5.557 | 2.01× | 11.124 | 8.315 | 1.34× |
| Components | Kron 14 | 6.651 | 7.694 | 0.86× | 9.559 | 2.971 | 3.22× |
| Components | Urand 14 | 10.755 | 10.516 | 1.02× | 10.677 | 3.328 | 3.21× |
| Components | Kron 16 | 24.802 | 30.694 | 0.81× | 31.345 | 11.923 | 2.63× |
| Components | Urand 16 | 45.955 | 46.920 | 0.98× | 47.350 | 14.023 | 3.38× |
| Triangles | Kron 14 | 74.256 | 67.515 | 1.10× | 123.938 | 66.224 | 1.87× |
| Triangles | Urand 14 | 32.364 | 23.841 | 1.36× | 39.493 | 15.133 | 2.61× |
| Triangles | Kron 16 | 722.624 | 466.959 | 1.55× | 1020.571 | 495.306 | 2.06× |
| Triangles | Urand 16 | 159.594 | 104.549 | 1.53× | 195.996 | 64.718 | 3.03× |

Table 6. Median solve ms at the same core count, R×T = ranks × threads per rank. Ratios above 1 favor the threaded configuration.

At four cores, threads beat extra ranks for PageRank (1.18–2.01×) and Triangles (1.10–1.55×): smaller gathers and fewer remote row requests. Components stays near parity (0.81–1.02×) because its time is the per-round label exchange.

### b. The R×T sweep against stock GAP at equal workers

| Kernel | Graph | 1×1 | 2×1 | 4×1 | 1×2 | 2×2 | 4×2 | 2×4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PageRank | Kron 14 | 1.17× | 0.87× | 0.46× | 1.09× | 0.54× | **0.28×** | 0.44× |
| PageRank | Urand 14 | 1.07× | 0.69× | 0.33× | 1.02× | 0.52× | **0.21×** | 0.29× |
| PageRank | Kron 16 | 1.09× | 0.92× | 0.57× | 1.09× | 0.82× | **0.37×** | 0.52× |
| PageRank | Urand 16 | 0.87× | 0.70× | 0.36× | 0.94× | 0.72× | **0.30×** | 0.43× |
| Components | Kron 14 | 0.61× | 0.16× | 0.12× | 0.53× | 0.10× | **0.08×** | 0.08× |
| Components | Urand 14 | 0.68× | 0.17× | 0.08× | 0.54× | 0.08× | **0.06×** | 0.05× |
| Components | Kron 16 | 0.57× | 0.20× | 0.17× | 0.52× | 0.13× | **0.09×** | 0.08× |
| Components | Urand 16 | 0.65× | 0.13× | 0.07× | 0.43× | 0.06× | **0.05×** | 0.04× |
| Triangles | Kron 14 | 0.46× | 0.25× | 0.22× | 0.47× | 0.24× | **0.22×** | 0.28× |
| Triangles | Urand 14 | 1.03× | 0.40× | 0.25× | 1.04× | 0.35× | **0.23×** | 0.26× |
| Triangles | Kron 16 | 0.38× | 0.20× | 0.14× | 0.40× | 0.22× | **0.18×** | 0.24× |
| Triangles | Urand 16 | 1.03× | 0.34× | 0.27× | 1.03× | 0.42× | **0.22×** | 0.26× |

Table 7. Stock GAP median at R×T threads ÷ median solve time at R×T. Bold: 4×2, all eight cores, against GAP at 8 threads. Solve medians are in the [hybrid](results/gap_v1_hybrid/summary.csv) and [R×1](results/gap_v1_mpi_phases/summary.csv) summaries.

| Kernel | Graph | GAP 8T ms | Ours 4×2 solve ms | Ours 4×2 total ms | GAP ÷ solve | GAP ÷ total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PageRank | Kron 16 | 3.32 | 8.99 | 12.19 | 0.37× | 0.272× |
| PageRank | Urand 16 | 2.55 | 8.61 | 12.34 | 0.30× | 0.207× |
| Components | Kron 16 | 2.34 | 27.52 | 289.66 | 0.09× | 0.008× |
| Components | Urand 16 | 2.04 | 42.10 | 367.05 | 0.05× | 0.006× |
| Triangles | Kron 16 | 61.28 | 341.39 | 504.95 | 0.18× | 0.121× |
| Triangles | Urand 16 | 19.05 | 88.42 | 289.94 | 0.22× | 0.066× |

Table 8. Scale-16 medians: stock GAP at 8 threads against our 4×2 hybrid. GAP times the kernel only, so ÷ solve is like-for-like; ÷ total adds our conversion and distribution. Below 1× means GAP is faster. Scale 14: [summary](results/gap_v1_hybrid/summary.csv).

One-thread points beat stock GAP in 5 of 36 cases, hybrids in 5 of 48, all at 1×2 (PageRank Kron 14 1.09×, PageRank Urand 14 1.02×, Triangles Urand 14 1.04×, PageRank Kron 16 1.09×, Triangles Urand 16 1.03×). At 4×2 against GAP's 8 threads they reach only 0.05–0.37×: GAP sends no messages.

## Results (continued) and conclusion

**c. Fewer ranks, more threads.** At eight workers, 2×4 had a lower solve median than 4×2 for PageRank on 4 of 4 graphs and Triangles on 4 of 4, but for Components on 0 of 4, where the exchange dominates.

**d. Parallel efficiency.** E = S / P, with S = stock GAP's 1-thread median ÷ the measured median and P = workers: cost against the baseline, not self-scaling.

| Kernel | GAP 8T | 4×1 | 1×2 | 2×2 | 4×2 | 2×4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PageRank | 71%–78% | 26%–54% | 89%–107% | 41%–78% | 15%–29% | 21%–41% |
| Components | 50%–66% | 6%–10% | 38%–40% | 6%–8% | 3%–4% | 3%–4% |
| Triangles | 72%–91% | 14%–24% | 40%–107% | 21%–33% | 15%–21% | 19%–24% |

Table 9. Efficiency range across the four graphs.

**e. Patched GAP against stock GAP.**

| Patch | Stock run | Geomean | Worst | Faster | Below 0.90× |
| --- | --- | ---: | ---: | ---: | ---: |
| PageRank v1 | archived | 0.948 | 0.64× (Urand 16 4T) | 7 of 16 | 5 of 16 |
| PageRank v2 | same-session stock | 1.010 | 0.86× (Urand 16 8T) | 10 of 16 | 2 of 16 |
| Components | archived | 1.011 | 0.92× (Urand 14 4T) | 8 of 16 | 0 of 16 |
| Triangles | archived | 1.033 | 0.97× (Kron 14 4T) | 14 of 16 | 0 of 16 |

Table 10. Speedup over stock GAP, 4 graphs × 1/2/4/8 threads.

**f. Scale-18 check.** We generated Kron and Urand at scale 18 with the same pipeline (Kron 173,984 active vertices and 7.61M arcs; Urand 262,144 and 8.39M), re-ran stock GAP in the same session, and used the same 2 × 8-trial protocol. PageRank's gap to GAP narrows with size, and 2×2 now beats GAP at 4 threads on Kron 18 (1.17×). The Components and Triangles ratios against GAP are essentially unchanged, so their overhead (label exchange, remote row fetches) scales with the graph, not just on small inputs. Components setup is 88%–91% of its total time.

| Kernel | Graph | 4×1 ÷ 2×2, s16 | 4×1 ÷ 2×2, s18 | GAP 8T ÷ 4×2, s16 | GAP 8T ÷ 4×2, s18 |
| --- | --- | ---: | ---: | ---: | ---: |
| PageRank | Kron | 1.44× | 1.56× | 0.37× | 0.55× |
| PageRank | Urand | 2.01× | 1.94× | 0.30× | 0.47× |
| Components | Kron | 0.81× | 0.84× | 0.09× | 0.10× |
| Components | Urand | 0.98× | 0.83× | 0.05× | 0.05× |
| Triangles | Kron | 1.55× | 1.45× | 0.18× | 0.16× |
| Triangles | Urand | 1.53× | 1.36× | 0.22× | 0.24× |

Table 11. Solve-time ratios at scale 16 (s16) and 18 (s18); above 1 favors the first term. [Scale-18 summary](results/gap_v1_scale18/summary.csv)

### 8. Limitations and conclusion

Graph size alone does not explain the gap to GAP: at scale 18 it narrows only for PageRank. The containers share one PC's cores, caches, and memory bandwidth, so ranks are not independent machines; label propagation needs more rounds than Shiloach–Vishkin; the R×T sweep uses archived GAP medians (small drift in the PageRank re-run); and rank 0 loads the whole graph.

Hybrid MPI+OpenMP is the better use of a fixed core count: threads beat the one-thread run at the same rank count in 45 of 48 configurations and extra ranks at equal cores for PageRank and Triangles, but not a tuned shared-memory baseline on one machine. The GAP patches gained slightly for Triangles, were neutral for Components, and PageRank v2 recovered most of v1's losses but missed our 0.90× floor.

## References and reproduction

### References

1. Scott Beamer, Krste Asanović, and David A. Patterson. [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619), arXiv:1508.03619, version 4.

2. GAP Benchmark Suite authors, [GAP v1.0 reference code](https://github.com/sbeamer/gapbs/commit/e767504cd438e4e9fb53adc892af5d156556df22). The Noxans [patch](experiments/gap_v1/kernels.patch) includes separate [license attribution](experiments/gap_v1/LICENSE-GAP).

3. Jiawen Sun, Hans Vandierendonck, and Dimitrios S. Nikolopoulos. [VEBO: A Vertex- and Edge-Balanced Ordering Heuristic](https://arxiv.org/abs/1806.06576).

4. Open MPI. [Launching with SSH](https://docs.open-mpi.org/en/main/launching-apps/ssh.html), [MPI_Init_thread](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Init_thread.3.html), and [MPI_Allreduce](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Allreduce.3.html).

5. OpenMP Architecture Review Board. [OpenMP API Specification 5.2](https://www.openmp.org/spec-html/5.2/openmp.html).

### Reproduce the experiments

Run from the Linux workspace that holds the cluster and the generated inputs; the [GAP v1.0 guide](GAP_V1.md) covers the source archive and inputs.

```sh
sh scripts/run_gap_v1_hybrid.sh --results results/gap_v1_hybrid_reproduction
sh scripts/run_gap_v1.sh gap-v1-source.tar.gz --kernels pr --no-mpi \
  --results results/gap_v1_pr_overdecomp_reproduction
sh scripts/run_gap_v1.sh gap-v1-source.tar.gz --mpi-only \
  --results results/gap_v1_mpi_phases_reproduction
```

Each run writes the input manifest, verification results, every measured trial, and a summary of medians, IQRs, and per-block medians. `scripts/check_report.py` recomputes every table in this report from those CSVs.

### Individual contributions

**Raahim Ibrar:** wrote the code; all runs were on Raahim's machine. **Talal Shahid:** made and ran the benchmarks. **Ibrahim Babar:** checked correctness, including edge cases and testing. The report and slides were a collaborative effort.

### AI assistance

Codex and Claude Code assisted with implementation, benchmark automation, verification, and report and slide preparation. The team reviewed the code, and every reported result comes from the recorded runs.
