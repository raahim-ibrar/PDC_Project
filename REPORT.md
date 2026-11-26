# Three GAP Graph Kernels with OpenMP and MPI

Noxans · CS-3006 · Section B · Paper 5

Raahim Ibrar (23i-0612), Talal Shahid (23i-0594), Ibrahim Babar (23i-0040)

## Implementation

**PageRank**. Synchronous pull PageRank scans incoming CSR rows and reads one contribution per incoming edge, for O(V + E) work per round. Use damping 0.85, redistribute dangling mass uniformly, and stop at L1 change below 1e-10. MPI gathers contributions every iteration, reduces dangling mass and error, then gathers final ranks. The work-aware partition uses cumulative v + offset[v]. The equal-vertex MPI baseline and all OpenMP variants retain the same update rule.

**Weakly Connected Components**. Make edges undirected. The minimum vertex ID propagates by one edge per synchronous round until no label changes. Each round scans the graph, and long paths can require many rounds. OpenMP updates labels in parallel. The full MPI baseline exchanges label vectors with Allgatherv. The sparse version discovers cross-rank neighbors once, then sends only changed labels to their subscribers. Independent union-find computes canonical minimum-ID labels.

**Triangle Counting**. Build sorted forward lists in increasing vertex ID after removing self-loops and merging duplicate undirected edges. For u < v < w, intersect the forward lists of u and v and count w exactly once. OpenMP splits source rows. MPI fetches deduplicated remote forward lists in two batched exchanges per trial and sums 64-bit local counts. The adaptive variant probes the longer list by binary search when it is at least eight times longer. Otherwise it keeps the two-pointer merge.

## Evaluation protocol

We used scaled-down, undirected Kron and Urand at 4,096 and 16,384 vertices. The generator samples 16 edge candidates per vertex, removes self-loops, and deduplicates and symmetrizes the result. Kron uses GAP's 0.57/0.19/0.19/0.05 quadrant probabilities and shuffled vertex IDs. Urand samples endpoints uniformly. These are reproducible samples of the same graph families as GAP, at reduced scales.

The Ryzen 9 6900HX host exposes 8 cores and 16 logical CPUs. The WSL environment reported 7.4 GiB RAM. All measurements use the same Ubuntu 24.04 Linux image, GCC 13.3 Release build, and Open MPI 4.1.6. The MPI cluster maps one rank per container on a single PC.

Each graph and kernel use a serial baseline plus 1, 2, and 4 OpenMP threads or MPI ranks. PageRank adds three OpenMP schedules and a work-balanced MPI partition. Connected Components adds sparse MPI exchange. Triangle Counting adds adaptive OpenMP and MPI modes. For all 168 configurations we ran one warm-up and 16 measured trials. Timing includes graph conversions, partition setup, solver allocations and communication. MPI uses the maximum elapsed time across ranks. Loading, launch, verification and diagnostic reductions are outside the timer.

## Verification

MPI ranks ran on distinct container hostnames at 1, 2 and 4 ranks. The four-rank MPI_Allreduce test returned 10. Fixtures covered dangling and isolated vertices, empty rank ranges, reversed and duplicate edges, and self-loops. The triangle fixture yielded 3 weak components and 2 triangles across backends.

Every measured result passed verification. The largest PageRank push residual was 3.98e-11. Connected Components labels matched union-find on every input. Triangle counts matched an exhaustive check on tiny graphs and a serial ordered intersection on benchmark graphs.

## Results

| Graph | Kernel | Serial ms | OMP4 ms | MPI4 ms | OMP4 x | MPI4 x |
| --- | --- | --- | --- | --- | --- | --- |
| kron 4096 | PageRank | 2.43 | 0.75 | 6.04 | 3.23 | 0.40 |
| kron 4096 | Connected Components | 12.92 | 13.06 | 11.75 | 0.99 | 1.10 |
| kron 4096 | Triangle Counting | 23.09 | 12.97 | 20.25 | 1.78 | 1.14 |
| urand 4096 | PageRank | 1.82 | 0.70 | 6.47 | 2.60 | 0.28 |
| urand 4096 | Connected Components | 17.67 | 17.52 | 17.82 | 1.01 | 0.99 |
| urand 4096 | Triangle Counting | 17.84 | 13.05 | 17.36 | 1.37 | 1.03 |
| kron 16384 | PageRank | 18.60 | 6.30 | 15.08 | 2.95 | 1.23 |
| kron 16384 | Connected Components | 53.26 | 51.91 | 56.59 | 1.03 | 0.94 |
| kron 16384 | Triangle Counting | 144.20 | 64.54 | 112.26 | 2.23 | 1.28 |
| urand 16384 | PageRank | 7.14 | 2.01 | 8.43 | 3.55 | 0.85 |
| urand 16384 | Connected Components | 67.68 | 66.82 | 84.03 | 1.01 | 0.81 |
| urand 16384 | Triangle Counting | 76.50 | 56.09 | 73.64 | 1.36 | 1.04 |

Four-rank PageRank partition comparison

| Graph | Equal max/mean | Balanced max/mean | Equal ms | Balanced ms |
| --- | --- | --- | --- | --- |
| kron 4096 | 1.121 | 1.000 | 6.04 | 5.92 |
| urand 4096 | 1.004 | 1.001 | 6.47 | 4.69 |
| kron 16384 | 1.042 | 1.000 | 15.08 | 15.82 |
| urand 16384 | 1.006 | 1.000 | 8.43 | 7.99 |

At four MPI ranks, speedups versus serial ranged from 0.28x to 1.28x on these workloads. The best OpenMP speedup was 4.08x for PageRank on kron 16384 with omp-dynamic256 at 4 workers. A speedup below 1.00x means the parallel run took longer than the serial baseline.

The work-balanced four-rank PageRank version had a lower median than the equal-vertex version on 3 of 4 inputs. The max/mean ratio measures estimated vertex and edge work. Runtime also includes data exchange and synchronization, so a smaller ratio alone cannot predict a lower median.

Run-to-run variation matters. An earlier run of the same PageRank partition comparison showed 15.35 ms for equal ranges and 12.92 ms for balanced ranges on larger Kron. The final matrix uses the rerun shown in the table. The two runs support the improved balance finding and leave the runtime effect uncertain.

PageRank and the full-vector Connected Components baseline exchange O(V)-sized vectors during iteration. Sparse Connected Components retains global ID indexing but sends updates only to subscribers. Triangle Counting exchanges the requested rows once per trial, and heavily shared rows can still generate substantial traffic. Rank 0 holds the input and prepares the graph before distribution. The WSL bridge results describe one physical PC. Full-size and multi-host scaling remain unmeasured.

## Connected Components and Triangle Counting optimizations

Four-rank Connected Components exchange

| Graph | Full ints | Sparse ints | Full ms | Sparse ms |
| --- | --- | --- | --- | --- |
| kron 4096 | 49,152 | 42,378 | 11.75 | 15.10 |
| urand 4096 | 49,152 | 67,626 | 17.82 | 18.91 |
| kron 16384 | 245,760 | 154,910 | 56.59 | 63.16 |
| urand 16384 | 196,608 | 313,316 | 84.03 | 76.62 |

Payload is the logical count of integers sent to peer ranks during update rounds. Sparse updates carry both vertex ID and label. Timing includes subscriptions, metadata and the final gather as well. A smaller payload can still take longer when many vertices have neighbors on other ranks.

Four-worker Triangle Counting

| Graph | OMP merge ms | OMP adaptive ms | MPI merge ms | MPI adaptive ms |
| --- | --- | --- | --- | --- |
| kron 4096 | 12.97 | 12.71 | 20.25 | 21.32 |
| urand 4096 | 13.05 | 13.15 | 17.36 | 17.15 |
| kron 16384 | 64.54 | 67.24 | 112.26 | 119.03 |
| urand 16384 | 56.09 | 55.93 | 73.64 | 74.18 |

The 8:1 threshold is a fixed project choice across every graph and worker count. Probing avoids scanning long lists when few values need checking. Similar-length lists still use a linear merge. Setup and remote row exchanges use the same path in both MPI variants.

The complete CSVs include [all trials](results/cluster_trials.csv) and the [summary with IQR and efficiency](results/cluster_summary.csv).

## Attribution

OpenAI Codex assisted with implementation, validation, and preparation of this report and the defense slides.

- [Beamer, Asanovic and Patterson. The GAP Benchmark Suite, v4.](https://arxiv.org/abs/1508.03619)
- [GAP reference code, including synchronous pr_spmv.cc.](https://github.com/sbeamer/gapbs)
- [Sun et al. VEBO: A Vertex- and Edge-Balanced Ordering Heuristic.](https://arxiv.org/abs/1806.06576)
- [Open MPI, SSH launch documentation.](https://docs.open-mpi.org/en/main/launching-apps/ssh.html)
