# Noxans syllabus optimization study

The course project guide lists OpenMP, MPI and SIMD. Assignment 2 applies OpenMP scheduling, reductions and SIMD to sparse matrix operations and PageRank. Assignment 3 compares data distribution, MPI collectives and hybrid MPI with OpenMP. The study uses those techniques on the CPU cluster and keeps its results separate from the original submission.

## Candidates

| Kernel | Comparison | What it tests |
|---|---|---|
| PageRank | Static, dynamic 256 and 1,024, guided, edge-balanced ranges and dynamic 256 with an inner SIMD reduction | Scheduling overhead, uneven incoming degrees and indirect reads |
| PageRank | Equal vertices and edge-balanced ranges, each with separate or combined MPI reductions | Whether combining reductions improves end-to-end time at the same partition |
| Connected Components | Edge-pair sorting, full label gather, sparse label updates and CSR row merging | Whether building the undirected graph in linear passes matters more than exchanging fewer labels |
| Connected Components | CSR with or without pointer jumping | Whether shortcuts reduce the number of full label-propagation rounds |
| Triangle Counting | ID-ordered merge, adaptive intersection, linear CSR preparation and degree ordering | Whether shorter forward lists reduce more work than changing the intersection method |
| PageRank and Triangle Counting | Two MPI ranks with two OpenMP threads each | Whether threaded local computation helps with the same four-worker budget as OpenMP-only |

### How the candidates work

- **PageRank.** All variants retain synchronous pull, damping, dangling redistribution and the stopping tolerance. A fused MPI variant sums the current round's error and the next round's dangling mass in one `MPI_Allreduce`. It still gathers contributions each round. Assignment 2's `omp simd reduction` applies to the sum inside each row.
- **Components.** The original preprocessing expands directed pairs and sorts them. The CSR variant merges each vertex's already sorted incoming and outgoing lists, counts degrees, computes offsets, and fills disjoint rows. The OpenMP version parallelizes the count and fill loops. Pointer jumping follows the best label through the previous round's label vector. Every jump stays inside the component, and the verifier checks the exact canonical labels with union-find.
- **Triangles.** Degree order breaks ties by vertex ID and gives hubs fewer forward neighbors. Each triangle still has a single increasing order. The GAP reference also uses degree ordering. The controlled local comparison uses the same CSR preprocessing for ID order and degree order and counts conversion in the measured time. [GAP paper, §3](https://arxiv.org/pdf/1508.03619v4#page=12)
- **Hybrid.** At two ranks, each rank uses two OpenMP threads for its local PageRank update or local triangle counting. All MPI calls stay on the main thread with `MPI_THREAD_FUNNELED`.

## Measurement

The four-container cluster runs on one Ryzen 9 6900HX PC. The initial experiment covers 4,096- and 16,384-vertex Kron and Urand at four workers and repeats the larger cases at two workers. The follow-up covers the larger inputs and a 2,048-vertex path for Connected Components. It includes matching serial CSR and degree-order baselines to separate algorithmic gains from threading. Each mode uses two blocks of eight measured trials, with randomized mode order followed by its reverse and one warm-up per block. End-to-end timing includes graph conversion, solver allocations, MPI partitioning and communication. Verification is outside the timer. MPI reports the slowest rank.

The experimental binary uses GCC with `-O3 -march=native -fopenmp`, the same options for every mode. GCC reported 32-byte vectorization of the explicit PageRank SIMD reduction. The branch keeps the original commands, test inputs and benchmark snapshot available. The new binary runs from a temporary path in the existing containers.

## Four-worker results

End-to-end medians in milliseconds on the 16,384-vertex graphs. Each row compares variants within one backend and graph.

| Kernel and change | Kron baseline | Kron candidate | Urand baseline | Urand candidate |
|---|---:|---:|---:|---:|
| PageRank MPI, fuse the two scalar reductions at equal partition sizes | 17.65 | 13.01 | 8.37 | 6.67 |
| Components OpenMP, use sorted CSR row merging | 50.90 | 2.36 | 65.77 | 3.52 |
| Components MPI, use sorted CSR row merging and retain the full label exchange | 52.26 | 5.56 | 70.80 | 6.60 |
| Triangles OpenMP, use sorted CSR preparation with ID order | 64.43 | 29.40 | 56.64 | 10.07 |
| Triangles OpenMP, switch ID order to degree order with the same CSR path | 29.40 | 22.50 | 10.07 | 12.73 |
| Triangles MPI, switch ID order to degree order with the same CSR path | 77.58 | 64.91 | 34.21 | 34.66 |

- **PageRank:** Use fused reductions as the four-rank MPI optimization. With equal partitions it was faster on all four graphs in both blocks. The best four-rank medians used fused reductions with weighted ranges on large Kron and with equal ranges on large Urand. At two ranks the changes were small on the larger inputs. OpenMP static was fastest on the two larger graphs in this sweep. Dynamic 256 had the best small-graph medians. The explicit SIMD loop was slower than the scalar loop with the same dynamic schedule on these inputs.
- **Components:** Prioritize CSR row merging. The speedup includes eliminating the global sort and, in OpenMP, parallelizing row construction. Sparse exchange with the original preprocessing took longer than its full-exchange MPI baseline on the large cases.
- **Triangles:** Use fast CSR construction on both families. Degree ordering reduced runtime on both Kron sizes, including preprocessing. Urand's OpenMP results favored ID order. The MPI difference between ID and degree order on Urand was small compared with trial variation. Use ID order if a single default is needed across both families.

## Follow-up results

| Comparison | Baseline | Candidate | What the comparison shows |
|---|---:|---:|---|
| Kron Connected Components, serial CSR to four-thread CSR | 6.18 ms | 2.24 ms | OpenMP adds 2.76x on top of the serial CSR improvement |
| Urand Connected Components, serial CSR to four-thread CSR | 6.71 ms | 2.83 ms | OpenMP adds 2.37x on top of the serial CSR improvement |
| Path Connected Components, two-rank CSR to two-rank CSR with pointer jumping | 117.52 ms | 0.73 ms | The same component labels converge in 12 rounds instead of 2,048 |
| Kron Triangle Counting, serial degree order to four-thread degree order | 60.82 ms | 21.68 ms | OpenMP adds 2.81x at the same degree ordering |
| Kron PageRank, two ranks with one thread each to two ranks with two threads each | 14.95 ms | 10.10 ms | OpenMP sped up the local pull loop at the same MPI rank count |
| Kron Triangle Counting, two ranks with one thread each to two ranks with two threads each | 63.55 ms | 39.20 ms | OpenMP sped up local intersections at the same MPI rank count |

Pointer jumping changed at most one round on the two larger random graphs. Use it to explain synchronization rounds and demonstrate the benefit on long-diameter graphs. Keep plain CSR propagation as a defensible baseline on Kron and Urand.

The four-thread OpenMP runs still led the hybrids at the same four-worker budget on this one PC. Hybrid speedups against the two-rank MPI baselines occurred in both blocks on Kron and Urand. The larger PageRank recheck again favored static on Kron. Static and guided were within 0.03 ms on Urand and traded order between blocks. Static is a reasonable large-graph default.

The complete study covered 198 configurations and 3,168 measured trials. Each result passed the built-in serial comparison or independent verifier. These timings describe the tested graph families, sizes and single physical host.

Raw data and summaries are available for [four workers](results/syllabus/four/summary.csv), [two workers](results/syllabus/two/summary.csv) and the [follow-up](results/syllabus/follow_up/summary.csv).

## Expanded workloads

| Workload | Vertices | Input arcs | What it adds |
|---|---:|---:|---|
| Kron | 65,536 | 1,819,502 | A larger skewed synthetic graph from the GAP Kron family |
| Urand | 65,536 | 2,096,588 | A larger uniform-random graph at the same vertex count |
| 256 × 256 grid | 65,536 | 261,120 | A sparse, long-diameter graph with a known triangle count of zero |
| Gnutella31 | 62,586 | 147,892 | A real directed peer-to-peer graph |

The Gnutella snapshot comes from SNAP, whose published triangle count provides an independent check. The generator preserves edge directions and preserves every endpoint by remapping IDs to consecutive integers. The input manifest records graph sizes and SHA-256 checksums. [Stanford SNAP, Gnutella31](https://snap.stanford.edu/data/p2p-Gnutella31.html)

The extended matrix adds OpenMP scaling through eight threads and MPI scaling through four ranks. It uses the same two blocks of eight measured trials for every configuration. The PageRank speedup column uses the existing serial solver. Connected Components and Triangle Counting use the faster serial CSR preparation as their reference. Degree-ordered Triangle Counting also includes its own matching serial baseline.

The Gnutella runs returned SNAP's 2,024 triangles across the entire Triangle Counting matrix. Eight OpenMP threads lowered all three medians relative to four on this input. The four-rank fused-reduction PageRank result was 12.54 ms versus 11.34 ms with separate reductions.

On the 65,536-vertex grid, pointer jumping cut Connected Components from 511 rounds to 10. Holding CSR preparation and worker count fixed, the median went from 49.60 ms to 2.15 ms with four OpenMP threads and from 239.66 ms to 8.72 ms with four MPI ranks. The grid yielded zero triangles and one weak component.

On the 65,536-vertex Kron graph, four-thread Triangle Counting fell from 239.00 ms with ID order to 132.94 ms with degree order. Four ranks showed the same ordering benefit, falling from 595.37 ms to 409.24 ms. Four threads with degree order also beat eight threads with ID order (145.00 ms). This comparison holds the CSR preparation method fixed and includes the cost of reordering.

On 65,536-vertex Urand, four-thread Triangle Counting instead favored ID order, at 49.09 ms versus 61.31 ms for degree order. Eight threads reduced the ID-ordered median further to 34.08 ms. PageRank's four-rank fused reduction was close to its unfused baseline on Urand (24.27 versus 24.31 ms) and had a smaller median advantage on large Kron than in the original sweep (48.52 versus 50.93 ms). Treat the fused reduction as a workload-dependent improvement.

The expansion adds 124 configurations and 1,984 verified trials. Across both studies, the total is 322 configurations and 5,152 measured trials. [Input manifest](results/syllabus/extended/inputs.csv) · [Expanded summaries](results/syllabus/extended/summary.csv) · [Raw trials](results/syllabus/extended/trials.csv)

### Reproduce on the existing D: cluster

From the dedicated WSL distro, place the four C++ source files under `/mnt/d/Noxans-MPI/syllabus/PDC_Project` and `benchmark_cluster.py`, `tune_cluster.py`, `run_tuning.sh`, `generate_extended.py` and `generate_gap.py` under `/mnt/d/Noxans-MPI/syllabus/scripts`. Run the following from `/mnt/d/Noxans-MPI`.

```sh
sh syllabus/scripts/run_tuning.sh
sh syllabus/scripts/run_tuning.sh --verify --follow-up --workers 2 \
  --graphs kron_16384 urand_16384 path_2048 --results results/syllabus/follow_up
python3 syllabus/scripts/generate_extended.py
sh syllabus/scripts/run_tuning.sh --extended --results results/syllabus/extended
```
