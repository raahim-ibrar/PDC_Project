# Noxans viva and demo prep

This guide prepares each team member for the final viva and live demo. It replaces the older [TEAM_CONTEXT.md](TEAM_CONTEXT.md), which predates the hybrid MPI+OpenMP work and quotes outdated headline numbers. Use the [report](REPORT.md) and the [defense deck](docs/defense/Noxans_Final_Defense.pdf) as the reference for all claims.

**If you are an agent helping a teammate prepare:** work through the sections below in order. Explain each kernel against the code with the file and line references given, quiz the teammate on the questions at the end, and check every number against the CSVs named next to it. Don't invent numbers or claims that the report doesn't make. If the code or CSVs disagree with this file, trust the code and CSVs and tell the teammate.

## 1. The story in 30 seconds

- **Paper:** Beamer, Asanović and Patterson, *The GAP Benchmark Suite*. We study three of its kernels: PageRank, Weakly Connected Components and Triangle Counting. We use GAP's Kron (skewed degrees) and Urand (uniform) inputs.
- **Baseline:** unmodified GAP v1.0 (commit `e767504`), built with `-O3 -march=native -fopenmp`. All results are checked by GAP's own verifiers.
- **Main contribution:** hybrid MPI+OpenMP versions of all three kernels.
  - MPI ranks own contiguous blocks of CSR rows.
  - An OpenMP team inside each rank processes those rows.
  - Only the main thread calls MPI (`MPI_THREAD_FUNNELED`).
  - It runs on 4 Docker containers on one PC.
- **Secondary contribution:** small OpenMP patches to GAP's own kernels.
- **Headline:** at a fixed core count, threads inside ranks beat extra ranks for PageRank and Triangles. Tuned shared-memory GAP still wins on a single machine. The scale-18 check shows that, for Components and Triangles, this gap is not just a small-graph effect.

## 2. Live demo runbook

### Before the viva (project PC)

1. Open the dedicated WSL distro from PowerShell. Don't use the regular Docker Desktop engine; it belongs to other projects.
   ```powershell
   wsl -d Noxans-MPI -u root --cd /mnt/d/Noxans-MPI
   ```
2. In that shell, start the cluster. The image `noxans-mpi:local` is already built from the current source. Rebuild it only if the C++ changed, using `docker compose -f cluster/compose.yaml build node1` from a checkout of this repo.
   ```sh
   unset DOCKER_HOST DOCKER_CONTEXT
   docker compose -f cluster/compose.yaml up -d --no-build --pull never --wait
   ```
3. Do a full dry run of section "Demo steps" below and check every expected output.

On any other Linux machine you need Git, Docker Engine, Docker Compose v2 and Python 3.11+. Clone the repo, build `node1`, and run the same commands from the repository root (see [cluster/README.md](cluster/README.md)).

### Demo steps (about 3 minutes)

Every command below is complete. Copy one line at a time into the WSL shell, from `/mnt/d/Noxans-MPI`, with the cluster running.

| # | What to run | What to point at |
|---|---|---|
| 1 | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4` | Four distinct container hostnames and `MPI_Allreduce sum = 10 (PASS)`. This proves 4 MPI ranks run in 4 containers. |
| 2 | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench pr /data/cycle.txt mpi-fused-hybrid 4 1` | PageRank at 4 ranks × 2 threads. `residual` is 0 and `iterations` is 1: the cycle 0→1→2→0 gives each vertex score 1/3. |
| 3 | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench cc /data/triangles.txt mpi-sparse-hybrid 4 1` | `result_count` = **3** components: {0,1,2,3}, {4,5} and {6}. |
| 4 | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench tc /data/triangles.txt mpi-adaptive-hybrid 4 1` | `result_count` = **2** triangles: (0,1,2) and (0,1,3). |
| 5 (optional) | Repeat 2–4 without `env OMP_NUM_THREADS=2` and with backends `mpi-fused`, `mpi-sparse`, `mpi-adaptive` | Same answers from the pure-MPI R×1 reference. |
| 6 (optional) | `python3 scripts/benchmark_cluster.py --verify-only` | Runs every backend on every fixture, including the hybrids at 1, 2 and 4 ranks × 1 and 2 threads. |

Fixture `triangles.txt` has edges 0-1, 0-2, 0-3, 1-2, 1-3, 4-5 and the isolated vertex 6.

Each command prints a CSV header and one row:
`kernel,backend,workers,vertices,input_csr_edges,trial,total_ms,iterations,residual,result_count,…,setup_ms,solve_ms`

graphbench verifies the warm-up trial and the timed trial against an independent serial solver on rank 0. If verification fails, it stops with an error instead of printing a row.

This was the output of a dry run on 2026-12-03 (timings will differ; headers omitted):
```text
rank 0 of 4 on node1 ... rank 3 of 4 on node4
MPI_Allreduce sum = 10 (PASS)
pr,mpi-fused-hybrid,4,3,3,1,3.928742,1,0,0,1.33333333333,0,0.169062,3.708763
cc,mpi-sparse-hybrid,4,7,10,1,1.966164,2,0,3,0,12,0.106002,1.817761
tc,mpi-adaptive-hybrid,4,7,10,1,3.909243,0,0,2,0,0,0.138274,3.722587
```
How to read the rows:
- **PageRank:** 1 iteration, residual 0.
- **Components:** 2 rounds, 3 components and 12 payload ints. In round 1, labels 1→0, 2→0, 3→0 and 5→4 are sent only to the ranks that subscribed to them. In round 2 nothing changes.
- **Triangles:** 2 triangles.

### Running the real datasets (if they ask)

The fixtures prove correctness. The GAP graphs are what the report measures. The cluster mounts the folder `data/` next to `cluster/` as `/data`, so on the project PC the graphs are `/data/gap_kron_16384.txt`, `gap_urand_16384.txt`, `gap_kron_65536.txt`, `gap_urand_65536.txt` and the scale-18 pair `gap_kron_262144.txt` and `gap_urand_262144.txt`. (In the submission ZIP the four smaller ones are in `src/data/`. The generator is `scripts/generate_gap.py`.)

Same command shape as above (all on one line). Only the graph, the trial count and, for PageRank, the tolerance change. The arguments are `KERNEL GRAPH BACKEND WORKERS TRIALS [PR_TOLERANCE]`. Use 3 trials instead of the default 16 so it finishes in seconds. The tolerance must be at most 1e-4, which is what the GAP-scale runs use.

| Kernel | Hybrid (4 ranks × 2 threads) | Pure MPI (4 ranks × 1) |
|---|---|---|
| PageRank | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench pr /data/gap_kron_16384.txt mpi-fused-hybrid 4 3 1e-4` | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench pr /data/gap_kron_16384.txt mpi-fused 4 3 1e-4` |
| Components | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench cc /data/gap_kron_16384.txt mpi-sparse-hybrid 4 3` | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench cc /data/gap_kron_16384.txt mpi-sparse 4 3` |
| Triangles | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench tc /data/gap_kron_16384.txt mpi-adaptive-hybrid 4 3` | `docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench tc /data/gap_kron_16384.txt mpi-adaptive 4 3` |

Swap in `gap_urand_16384`, `gap_kron_65536`, `gap_urand_65536` or the scale-18 files to change the graph. Other backends use the same command: `mpi-balanced` (PageRank), `mpi-csr` (the full-label Components and merge-only Triangles baseline), `mpi-degree` and `mpi-degree-hybrid` (Triangles). See [cluster/README.md](cluster/README.md). The scale-18 graphs take longer, mostly because each trial is verified against the serial solver; use 1 trial there.

Each trial prints one CSV row. Dry run on 2026-12-06 (4 ranks, 3 trials, headers omitted; timings are in ms and will differ):
```text
pr,mpi-fused-hybrid,4,12553,425860,1,4.438356,9,1.69069682144e-05,0,1.05106372302,0,1.443486,2.931279
cc,mpi-sparse-hybrid,4,12553,425860,1,81.622614,6,0,6,0,145826,72.751079,8.788835
tc,mpi-adaptive-hybrid,4,12553,425860,1,78.507428,0,0,2862425,0,0,34.036406,44.400349
pr,mpi-fused,4,65536,2096552,1,13.418848,6,1.60339427117e-05,0,1.00053281828,0,4.54516,8.795088
tc,mpi-adaptive-hybrid,4,65536,2096552,1,312.278169,0,0,5364,0,0,216.822867,95.387002
```
How to read them:
- Columns 4 and 5 are vertices and CSR edges. `gap_kron_16384` has 12,553 non-isolated vertices and 425,860 edges.
- `total_ms` is the whole trial: graph conversion, distribution and solve. `setup_ms` and `solve_ms` split it. Verification is outside the timer.
- PageRank: `iterations` (9 here) and `residual`, which is below the 1e-4 tolerance.
- Components: `iterations` is the number of label rounds, `result_count` is the number of components (6 here), and the 145,826 is the label payload ints sent.
- Triangles: `result_count` is the triangle count (2,862,425 for Kronecker 16384, 5,364 for uniform-random 65536). The Kronecker graph has far more triangles because of its hub vertices.
- Trial 1 is usually a little slower than trials 2 and 3 (warm-up).
- The same graphs at 16 trials are in `results/gap_v1_hybrid/` and `results/gap_v1_scale18/`; the report tables come from those.

Afterwards, stop the cluster: `docker compose -f cluster/compose.yaml stop`.

**If the live demo fails:**
- show `results/gap_v1_hybrid/verification.csv` (48 PASS rows) and `results/gap_v1_scale18/verification.csv` (18 PASS rows);
- then run `python3 scripts/check_report.py` (plain Python, no Docker). It recomputes every report table from the CSVs and prints four PASS lines.

## 3. How the code works

Read in this order:
1. [PDC_Project/graphbench.cpp](PDC_Project/graphbench.cpp) (the driver);
2. `distribute` in [PDC_Project/distributed.hpp](PDC_Project/distributed.hpp);
3. the three kernels;
4. [PDC_Project/graph_kernels.hpp](PDC_Project/graph_kernels.hpp) and [PDC_Project/pagerank.hpp](PDC_Project/pagerank.hpp) for the shared helpers and serial references.

### Driver and timing (`graphbench.cpp`)

- **`main` (line 391).** Hybrid backends call `MPI_Init_thread` with `MPI_THREAD_FUNNELED` and check the level provided. The rank count must equal the `WORKERS` argument.
- **`benchmark` (line 370).** Rank 0 loads the graph and computes a reference answer with a serial solver. Trial 0 is a verified warm-up; then the requested trials run, each one verified.
- **`run_mpi_trial` (line 284).**
  1. barrier, then **setup**: rank 0 converts the graph (undirected rows for CC, forward rows for TC), then `distribute`;
  2. barrier, then **solve**: the kernel.

  `setup_ms`, `solve_ms` and `total_ms` are each the maximum over ranks. Verification happens outside the timer.
- **`solve_distributed` (line 235)** maps each backend name to its function.

### Row ownership: `distribute` (`distributed.hpp` line 36)

- Rank r owns vertices `[bounds[r], bounds[r+1])`, an equal split by vertex count. Empty ranges are allowed, for example 3 vertices on 4 ranks.
- Rank 0 broadcasts the bounds, then uses `MPI_Scatterv` to send row lengths and neighbor IDs. Neighbor IDs stay global, and `owner(v)` finds the rank that owns any vertex.

### PageRank: `mpi_pagerank<true,true>` (line 91), backend `mpi-fused-hybrid`

- **Formula:** `new[v] = base + 0.85 × Σ score[u]/outdeg[u]` over in-neighbors u, with `base = (0.15 + 0.85 × dangling_mass)/n`.
  - Dangling mass is the score held by vertices with no out-edges. It is spread evenly over all vertices.
  - Stop when the L1 change is below the tolerance: 1e-10 by default, 1e-4 in the GAP comparison to match GAP.
- **One iteration:**
  1. Each rank computes `score/outdeg` for its own vertices.
  2. `MPI_Allgatherv` gives every rank the full contribution vector, because in-neighbors can be on any rank.
  3. Threads pull new scores, using `parallel for schedule(static)` with a reduction on both the error and the next dangling mass.
  4. One fused `MPI_Allreduce` carries both sums, so an iteration needs 2 collectives instead of 3 and every rank stops on the same iteration.
- **In-place update is safe:** scores are overwritten in place because each pull reads only the frozen gathered snapshot.
- **Verification** (`pagerank.hpp` line 321) uses a separate push step: the scores must sum to 1, the L1 difference from the serial reference must be ≤ 1e-6, and the push residual must be < 1e-4.

### Components: `mpi_components_sparse_hybrid` (line 314), backend `mpi-sparse-hybrid`

- **Algorithm: label propagation.** Each label starts as the vertex's own ID. Each round, every vertex takes the minimum label among itself and its neighbors (`next_label`, `graph_kernels.hpp` line 123).
- **Subscriptions, once** (`subscribe_to_remote_labels`, line 244). Each rank asks the owners for the remote labels its rows need, using `exchange`, which runs `MPI_Alltoall` for the sizes and then `MPI_Alltoallv` for the data. The hybrid then inverts these lists into `subscribers_of[vertex]`.
- **Each round:**
  1. Threads **read** `labels` (last round) and **write** only their own entries of `next_local_labels`, using `schedule(dynamic, 256)`. Each thread records its changed vertices in a private list. This double buffer means no races and no atomics.
  2. The main thread merges the lists. `MPI_Allreduce(OR)` checks whether anything changed; if not, `MPI_Gatherv` sends the labels to rank 0.
  3. Each changed `(vertex, label)` pair goes only to that vertex's subscribers.
- **Deterministic rounds:** the update is Jacobi-style (round k reads only round k−1), so the hybrid takes exactly the same rounds as `mpi-sparse`. Kron 16 takes 6 rounds and Urand 16 takes 5 at 4 ranks.
- **Verification:** an independent union-find (`graph_kernels.hpp` line 169) must give identical labels.
- **Where the time goes:** rank 0 builds the undirected rows serially during setup, and setup is about 88–91% of CC's total time at scale 18.

### Triangles: `mpi_triangle_count<true>` (line 391), backend `mpi-adaptive-hybrid`

- **Counting rule.** Rows are "forward": each vertex keeps only its higher-numbered neighbors, so each triangle u < v < w is counted once, from u. For each v in F(u), count the entries after v in F(u) that also appear in F(v).
- **All communication is up front.** Each rank requests the remote rows it needs, skipping the last entry of each row because nothing comes after it. Two `exchange` calls carry the requests and the replies, where each reply row is sent as `[length, ids…]`. The rows are stored as spans pointing into the receive buffer.
- **Counting** uses `parallel for schedule(dynamic, 64) reduction(+)`, then `MPI_Reduce(SUM)` to rank 0. No MPI happens during counting.
- **Adaptive intersection** (`count_row_triangles`, `graph_kernels.hpp` line 204): if one list is at least 8× longer than the other, binary-search the short list's entries; otherwise do a merge scan.
- **Why threads beat ranks here:** fewer ranks means fewer remote rows to fetch and store.

### Why not Shiloach–Vishkin over MPI?

Distributed SV exists (LACC, FastSV). But hooking needs remote writes, and shortcutting needs repeated remote reads, so each round needs several all-to-all exchanges. Our inputs converge in 5–6 label-propagation rounds, and CC's main cost is setup, not rounds. SV would pay off on high-diameter graphs such as road networks.

## 4. Direct patches to GAP (secondary)

The patches are in [experiments/gap_v1/kernels.patch](experiments/gap_v1/kernels.patch).
- **Measurement:** stock and patched GAP are built from the same release with the same flags. Both run on 4 graphs × 1, 2, 4 and 8 threads, 2 blocks × 8 trials.
- **Rule:** no configuration may fall below 0.90× of stock.

**Shared helper: `edge_ranges.h`.** It builds contiguous vertex ranges of roughly equal work, where the work before vertex v is `v + CSR_offset[v]`. Each boundary is a binary search over the CSR offsets.

| Patch | Change | Geomean | Faster | Worst | Below 0.90× |
|---|---|---:|---:|---|---:|
| PageRank v1 | one edge-balanced range per thread, static | 0.948 | 7 of 16 | 0.64× (Urand 16, 4T) | 5 |
| PageRank v2 | 4 ranges per thread, `schedule(dynamic, 1)` | 1.010 | 10 of 16 | 0.86× (Urand 16, 8T) | 2 |
| Components | edge-balanced ranges for SV hooking | 1.011 | 8 of 16 | 0.92× (Urand 14, 4T) | 0 |
| Triangles | cached lower-ID prefix lengths + binary search at 8× skew | 1.033 | 14 of 16 | 0.97× (Kron 14, 4T) | 0 |

- **PageRank v1 lost speed.** GAP's `dynamic, 64` already balances work at run time. A static split by edge count can't adapt, because time per edge varies with cache misses.
- **PageRank v2** restored run-time balancing. K = 4 was chosen on a pilot before the full run, and v2 was compared with stock GAP re-run in the same session. It still fails the 0.90× rule.
- **Components** is neutral; GAP's hooking and path compression are unchanged.
- **Triangles** gains slightly and consistently.

Source: [results/gap_v1/summary.csv](results/gap_v1/summary.csv) and [results/gap_v1_pr_overdecomp/summary.csv](results/gap_v1_pr_overdecomp/summary.csv).

### Why we did and didn't get improvements

Speedup = stock GAP time ÷ our time at the same thread or worker count. Above 1.00× is an improvement. In the viva, keep **measured** facts apart from **our explanation**: most explanations were not isolated by a separate experiment.

#### GAP patches

| Patch | Result | Measured | Our explanation |
|---|---|---|---|
| Triangles | Small gain | Geomean 1.033×, faster in 14 of 16, best 1.14× (Urand 16, 4T), worst 0.97× (Kron 14, 4T) | **Gain:** lower-ID prefix lengths are computed once, empty pairs are skipped, and very uneven pairs (8× or more) use binary search instead of a long merge. The merge is a hot loop (tc.cc:55–61, 46–53% of samples). **Why only small:** pairs of similar length still use GAP's merge, GAP's dynamic scheduling is unchanged, and memory misses remain (31–46%). We did not measure how often the binary search triggers. |
| Components | Neutral | Geomean 1.011×, faster in 8 of 16, best 1.22× (Urand 14, 2T), worst 0.92× (Urand 14, 4T) | **Why no clear gain:** only the division of the hooking loop among threads changed. The algorithm, the memory accesses at the root check (cc.cc:55) and the path-compression phase are the same. A fifth of samples are in the OpenMP runtime, and the patch removes no barrier from the round loop. Ranges balanced by arcs do not guarantee balanced time. |
| PageRank v1 | Slower | Geomean 0.948×, worst 0.64× (Urand 16, 4T) | **Why slower:** one fixed range per thread replaced GAP's `dynamic, 64`, so a thread that ran slow could not pass work to others. |
| PageRank v2 | Recovered, tiny gain | Geomean 1.010×, faster in 10 of 16, best 1.39× (Kron 16, 2T), worst 0.86× (Urand 16, 8T) | **Why it recovered:** 4 ranges per thread handed out dynamically restore run-time balancing. **Why still little gain:** GAP already balances well and PageRank is memory-bound, so dividing work differently cannot reduce memory traffic. It misses the 0.90× rule in 2 of 16 (Urand 14 and 16 at 8T). |

- **Control experiment for v1** ([summary.csv](results/gap_v1/summary.csv), mode `equal_vertices`): the same loop with equal vertex counts instead of edge weighting reached a geomean of only 0.938× against stock. So the loss is not mainly caused by the edge weighting; the changed loop with one static range per thread already loses. Edge weighting was slightly better than equal counts (geomean 1.01×, 14 of 16), but much worse on Urand 16 at 4T (stock 4.025 ms, equal 4.290 ms, edge-balanced 6.260 ms). We have not explained that cell.
- **Single large cells** such as 1.39× or 1.22× should not be presented as the typical gain. Quote the geomean.
- v1 and v2 come from different sessions; v2 was compared with stock GAP re-run in its own session.

#### Our hybrids

| Comparison | Result | Why |
|---|---|---|
| 2×2 against 4×1, PageRank | Better, 1.18–2.01× | Half the ranks means a third of the Allgatherv bytes (8n(R − 1): R = 2 against 4), while the same four cores compute. |
| 2×2 against 4×1, Triangles | Better, 1.10–1.55× | Fewer ranks request fewer remote rows, and `dynamic, 64` threads share uneven rows inside a rank. |
| 2×2 against 4×1, Components | No gain, 0.81–1.02× | Bytes also fall with fewer ranks, but solve time does not follow them here. Each round still has its collectives and waiting, and threads speed up only the local label loop, which adds its own barrier each round. |
| Adding a second thread at the same rank count | Better in 45 of 48 | Twice the cores with no extra messages. This is not an equal-cores comparison. |
| 2×4 against 4×2 | Better for PageRank and Triangles (4 of 4 each), worse for Components (0 of 4) | Same reasons as above for PageRank and Triangles. For Components the exchange dominates and more threads per rank did not help. |
| Against stock GAP, R×T | Mostly worse; hybrids ahead in only 5 of 48, all at 1×2 | GAP shares memory, sends no messages and has no distribution step. Our ranks exchange data over TCP between containers on one PC, and extra ranks add no memory bandwidth. At 1×2 no data crosses between ranks. |
| Total time, Components and Triangles | Limited | Rank 0 converts the graph alone (setup). Components' serial share f = 0.92–0.95 caps its whole-trial speedup at about 1.08×. Triangles has f = 0.14–0.62. |
| Scale 18 against scale 16 | PageRank closer to GAP; Components and Triangles about flat | PageRank's gathered data grows with vertices while compute grows with edges. The other two have exchanges that grow with the graph. GAP's own PageRank also slows once data leaves the L3 cache, which may contribute. |

**One-sentence answer:** we improved where we removed communication or wasted comparisons (threads instead of ranks, binary search on uneven lists), and we did not improve where the cost stayed the same (GAP's well-balanced loops, memory traffic, serial setup and per-round synchronization).

We do not claim separate gains for the fused Allreduce, the subscription-based exchange or the adaptive intersection inside our hybrids from this section; show a specific measurement before claiming one.

### Profiling stock GAP: hotspots and Roofline (report Table 3)

We profiled stock GAP v1.0 at 8 threads with Linux perf 6.8 on Kron and Urand at scales 16 and 18.
- **How:** [scripts/profile_gap_v1.sh](scripts/profile_gap_v1.sh) runs in a throwaway privileged container from the cluster image, so perf can read hardware counters without changing the host or the image. GAP is built with the study's flags plus `-g` (symbols only).
- **Kernel-only counters:** each kernel runs once with 1 trial and once with n trials. (n-trial − 1-trial) ÷ (n − 1) removes graph reading and building.
- **Hotspots:** `perf record` samples, reported by function and by source line.
- **Memory roof:** [scripts/stream_triad.cpp](scripts/stream_triad.cpp), a STREAM-style triad: 22.0 GB/s at 1 thread, 28.7 GB/s at 8 threads.
- [scripts/analyze_gap_v1_profile.py](scripts/analyze_gap_v1_profile.py) turns `results/gap_v1_profile/raw/` into the CSVs; `check_report.py` checks Table 3 and the Roofline numbers against them.

| Kernel | Hot line | Samples | libgomp | IPC | Cache miss s16 → s18 |
|---|---|---:|---:|---:|---:|
| PageRank | pr.cc:49 `incoming_total += outgoing_contrib[v]` | 55–62% | 7–9% | 0.67–0.93 | 3–4 → 23–47% |
| Components | cc.cc:55 hooking root check | 48–52% | 18–22% | 0.58–0.74 | 5–6 → 21–42% |
| Triangles | tc.cc:55–61 sorted-row merge (two lines) | 46–53% | 4–8% | 0.36–1.19 | 31–46 → 33–46% |

- **PageRank Roofline.** Per iteration: m + 5n flops, at least 8m + 32n bytes, so 0.13 flop/byte. The ridge point is about 26 flop/byte (8 cores × 32 single-precision flops/cycle × 2.9 GHz ÷ 28.7 GB/s), so PageRank is far into the memory-bound region. The DRAM roof is 0.13 × 28.7 ≈ 3.7 GFLOP/s.
- **Cache effect.** At scale 16 the working set (8–9 MiB) fits the 16 MiB L3, and GAP reaches 5.1–5.7 GFLOP/s, above the DRAM roof. At scale 18 (32–36 MiB) it drops to 4.1–4.6 GFLOP/s and the cache-miss rate jumps from 3–4% to 23–47%.
- **Components** spends about a fifth of its samples inside libgomp (barriers and scheduling: two barrier-ended loops per round). Its Karp–Flatt serial fraction at 8 threads is 0.07–0.14; PageRank and Triangles are at most 0.05. Karp–Flatt: e = (1/S − 1/p) ÷ (1 − 1/p).
- **Triangles** misses cache even at scale 16 (31–46%, against 3–6% for the others): each edge's merge reads a different neighbour row.
- **Link to our work.** The hot lines are exactly what we patched: PageRank's gather loop (v1/v2 ranges), CC's hooking loop (edge ranges), TC's merge (binary search at 8× skew). The memory-bound PageRank explains why splitting work evenly by edge count (v1) did not help: time per edge depends on cache misses, not on the count.

**Showing it in the viva:** open [results/gap_v1_profile/hotspots.csv](results/gap_v1_profile/hotspots.csv), [counters.csv](results/gap_v1_profile/counters.csv) and [roofline.csv](results/gap_v1_profile/roofline.csv), or a raw report such as [raw/hot_line_pr_gap_kron_65536.txt](results/gap_v1_profile/raw/hot_line_pr_gap_kron_65536.txt). Do not re-run the profile live; it installs perf in a container and takes several minutes.

### Cost models and MPI profile of our code (report §6, Table 5; deck slide 7)

**Communication model.** Rows are split into R equal vertex blocks. Counting from the code in `distributed.hpp`:

| Kernel | Bytes moved between ranks | Where it comes from |
|---|---|---|
| PageRank | 8n(R − 1) per iteration | Allgatherv of every rank's 8-byte contributions (each rank receives everyone else's block) |
| Components | 4S once, then 8 bytes per (changed vertex, subscribed rank) per round, at most 8S per round | S = remote vertices appearing in each rank's undirected rows. On Urand S ≈ n(R − 1): every rank needs almost every vertex. On Kron S = 0.86n (R = 2) to 2.2n (R = 4) |
| Triangles | 4Q + 4(Q + L) once | Q = remote forward rows a rank requests, L = their total length; one request Alltoallv and one reply Alltoallv |

- **The key point:** all three grow with n(R − 1), not with edges per rank. From 2 to 4 ranks the bytes grow 3.0× (PageRank), 2.5–3.0× (Components) and 3.3–3.4× (Triangles), while each rank's compute halves. That is the theory behind "threads beat extra ranks": threads add compute without adding bytes.
- [scripts/model_comm_volume.py](scripts/model_comm_volume.py) computes the model from the graph files (it simulates Components' rounds with the same min-label rule). It needs `data/`, so it is not run live.

**PMPI profile of our code.** [scripts/mpi_profile.cpp](scripts/mpi_profile.cpp) is an LD_PRELOAD library, like mpiP. It wraps each MPI call graphbench makes, records time and bytes per rank, and splits them into setup and solve using graphbench's two barriers per trial. It skips the warm-up trial, so its numbers cover exactly the 8 printed trials. [scripts/profile_mpi_hybrid.sh](scripts/profile_mpi_hybrid.sh) runs it on the cluster at 2×1, 4×1, 2×2 and 4×2 on the four main inputs (48 runs); [scripts/analyze_mpi_profile.py](scripts/analyze_mpi_profile.py) writes the CSVs.

| Kernel | MB per solve, scale 16, R = 2 → 4 | MPI share of solve, 4×1 | 4×2 | Largest solve call |
|---|---:|---:|---:|---|
| PageRank | 3.1–3.4 → 9.4–10.1 | 45–68% | 59–77% | Allgatherv |
| Components | 1.0–2.1 → 2.5–6.3 | 15–23% | 12–26% | Alltoall of counts (waiting) |
| Triangles | 1.1–1.3 → 3.6–4.4 | 2–13% | 3–22% | Alltoall of counts (waiting) |

- **Model = measurement.** The measured bytes equal the model in all 48 runs, byte for byte. graphbench's own Components label-payload counter also matches.
- **"Alltoall of counts (waiting)":** that Alltoall moves only 8–48 bytes. Its time is the wait for the slowest rank to finish building its requests, so it measures load imbalance, not transfer.

**Amdahl bound.** Rank 0 converts the graph and scatters it alone. The profile shows the other ranks idle in the first broadcast for 98–99% of Components and Triangles setup. Take f = the one-rank setup share as the serial fraction; then the total speedup at p workers is at most 1/(f + (1 − f)/p).

| Kernel | f | Bound at 8 workers | Measured at 8 workers (4×2, 2×4) |
|---|---|---|---|
| Components | 0.92–0.95 | 1.05–1.07× (never above 1/f = 1.05–1.08×) | 0.93–0.96×, 87–91% of the bound |
| Triangles | 0.14–0.62 | 1.50–3.99× | 61–86% of the bound |
| PageRank | 0.04–0.14 | 4.03–6.41× | only 16–52% of the bound: communication, not setup, limits it |

- No point with 2 or more ranks exceeds its bound ([results/gap_v1_model/amdahl.csv](results/gap_v1_model/amdahl.csv)).
- The 1×2 points (one rank, two threads) slightly exceed it, by 1–16%. They come from a different session whose serial setup ran 1–5% faster (PageRank's 1–3 ms setup up to 2× faster), so their real f was smaller.
- **What it means:** Components can never speed up its whole trial by more than about 8%, whatever the hardware, until rank 0's serial conversion is removed. That is why "each rank loads its own part of the graph" is our first item of future work.

## 5. Numbers to know

R×T means R ranks × T threads per rank. All times are median solve times.

| Claim | Value | Source |
|---|---|---|
| Equal cores, 4×1 ÷ 2×2 (above 1 means threads win) | PageRank 1.18–2.01×, Triangles 1.10–1.55×, Components 0.81–1.02× | Report Table 6 |
| Threads beat the one-thread run at the same rank count | 45 of 48 configurations | Report section 8 |
| Beat stock GAP at equal workers | hybrids 5 of 48 (all at 1×2); R×1 points 5 of 36 | Report Table 7 |
| All 8 cores (4×2) against GAP at 8 threads | 0.05–0.37× | Report Tables 7 and 8 |
| 2×4 against 4×2 at 8 workers | 2×4 faster for PageRank 4 of 4, Triangles 4 of 4, Components 0 of 4 | Report section 7c |
| Scale-18 check, GAP 8T ÷ 4×2 (scale 16 → 18) | PageRank 0.37→0.55× (Kron), 0.30→0.47× (Urand); Components and Triangles flat (0.05–0.24×) | Report Table 11, [results/gap_v1_scale18](results/gap_v1_scale18/summary.csv) |
| Scale 18: 2×2 against GAP at 4 threads, PageRank Kron | 1.17× (hybrid faster) | Report section 7f |
| PageRank arithmetic intensity / DRAM roof | 0.13 flop/byte; 3.7 GFLOP/s at 28.7 GB/s STREAM | Report Table 3 paragraph, [roofline.csv](results/gap_v1_profile/roofline.csv) |
| GAP PageRank achieved, scale 16 → 18 | 5.1–5.7 → 4.1–4.6 GFLOP/s | [roofline.csv](results/gap_v1_profile/roofline.csv) |
| Communication growth from 2 to 4 ranks | PageRank 3.0×, Components 2.5–3.0×, Triangles 3.3–3.4×; model = PMPI measurement in 48 of 48 runs | Report §6, Table 5 |
| MPI share of solve at 4×2 | PageRank 59–77%, Components 12–26%, Triangles 3–22% | Report Table 5, [summary.csv](results/gap_v1_mpi_profile/summary.csv) |
| Amdahl cap for Components | 1/f = 1.05–1.08× (f = 0.92–0.95) | Report §6, [amdahl.csv](results/gap_v1_model/amdahl.csv) |
| Inputs | Kron/Urand at scales 14, 16 (main) and 18 (check); Kron 18 = 173,984 vertices / 7.61M arcs | Report Table 1 and section 7f |

## 6. Likely viva questions

1. **Why `MPI_THREAD_FUNNELED` rather than `MULTIPLE`?** All MPI calls happen on the main thread, outside parallel regions, after the implicit barrier. FUNNELED is enough and cheaper.
2. **How do you avoid races in the CC hybrid?** Double buffering (read old labels, write new ones) and per-thread change lists. No atomics are needed.
3. **Why do threads beat ranks for PageRank and Triangles but not Components?** Fewer ranks means smaller all-gathers (PageRank) and fewer remote row fetches (Triangles). Components is dominated by the per-round label exchange and by serial setup, and threads shorten neither.
4. **Why does GAP still win?** It sends no messages and has no setup phase. Our containers share one PC's cores and memory bandwidth, and they communicate over TCP.
5. **Is it just because your graphs are small?** No. At scale 18, PageRank's gap narrows because its gathered data grows with vertices while its compute grows with edges. The Components and Triangles ratios stay flat because their communication grows with the graph.
6. **Is the timing fair?** Comparisons with GAP use solve time, because GAP's timer excludes building the graph. Setup (conversion and distribution) is timed separately and included in total time. Verification and printing are outside it. Each run uses 2 blocks × 8 trials with a discarded warm-up, and the block order is reversed in block 2. Each phase time is the maximum over ranks.
7. **How do you know the answers are right?**
   - GAP's own verifiers check its results.
   - graphbench checks every trial against an independent serial solver: push-style PageRank, union-find for CC, and brute force or serial counting for TC.
   - The 4×2 CC hybrid was repeated five times per graph with identical round counts.
8. **What does "fused" PageRank mean?** The error and the next dangling mass travel in one Allreduce, so an iteration needs 2 collectives instead of 3.
9. **Why did PageRank v1 get slower than GAP?** A static split by edge count can't adapt to uneven time per edge. v2 restored dynamic scheduling but still missed the 0.90× rule.
10. **What would you do next?** Run on real multi-node hardware; parallelize or distribute setup; send each rank only the PageRank contributions it needs instead of Allgatherv; consider SV for high-diameter graphs.
11. **Was AI used?** Yes. Codex and Claude Code assisted with implementation, benchmark automation, verification, and report and slide preparation. The team reviewed the code, and every reported result comes from the recorded runs.
12. **Did you profile?** Yes, stock GAP with Linux perf (sampling and hardware counters) at 8 threads. One source line takes about half the samples in each kernel: pr.cc:49 (55–62%), cc.cc:55 (48–52%), tc.cc:55–61 (46–53%). Report Table 3.
13. **Is PageRank compute-bound or memory-bound?** Memory-bound: 0.13 flop/byte against a ridge point of about 26. It beats the 3.7 GFLOP/s DRAM roof at scale 16 only because the graph fits in L3; at scale 18 it falls to 4.1–4.6 GFLOP/s.
14. **What limits Components' scaling?** Synchronization: about a fifth of its samples are in libgomp, and its Karp–Flatt serial fraction (0.07–0.14) is the highest of the three kernels.
15. **What did the instructor ask at the proposal defense?** To combine MPI and OpenMP. That is why all three kernels have hybrid MPI+OpenMP backends (report section 3).
16. **How much do you communicate, and how does it scale?** PageRank sends 8n(R − 1) bytes per iteration. Components sends 4S to subscribe and at most 8S per round. Triangles sends 4Q + 4(Q + L) once. All of these grow with n(R − 1), so from 2 to 4 ranks the bytes grow 2.5–3.4× while compute per rank halves. The PMPI profile measured exactly these bytes.
17. **Where does your MPI time go?** For PageRank, the Allgatherv (45–77% of solve time is MPI). For Components and Triangles, mostly waiting for the slowest rank at the first Alltoall of each exchange, which is load imbalance rather than bandwidth.
18. **What does Amdahl's law say about your code?** Rank 0's graph conversion is serial: f = 0.92–0.95 for Components, so its whole trial can never speed up by more than 1.05–1.08×. Our measurements respect the bound at every multi-rank point.

### Questions by rubric item

These follow the self-assessment rubric. Questions 1–18 above still apply.

#### A. Baseline, paper and theory

19. **What is the GAP Benchmark Suite?** A benchmark specification and reference code for graph processing. It fixes the kernels, input graphs, trial rules and verifiers so that systems can be compared fairly.
20. **Which kernels does GAP define, and which did you take?** Six: BFS, SSSP, PageRank, Connected Components, Betweenness Centrality and Triangle Counting. We took PageRank, Components and Triangles.
21. **What did you simplify or leave out from the paper?** BFS, SSSP and BC; GAP's real-world graphs (we use only generated Kron and Urand); and its large scales (we use 14 and 16, with 18 as a check).
22. **Kron against Urand?** Kron has a skewed degree distribution with a few very heavy vertices. Urand is uniform. Skew stresses load balance; Urand has little locality and makes each rank need almost every vertex.
23. **What is CSR and why use it?** One offset array and one flat neighbor array. It is compact, and a vertex's neighbors are contiguous in memory.
24. **Is your algorithm the same as GAP's?** Not for Components: GAP uses Shiloach–Vishkin hooking and compression, we use min-label propagation. PageRank is a pull iteration in both. Triangles counts ordered intersections in both, but GAP may relabel by degree first and our adaptive backend does not.
25. **State Amdahl's law.** With serial fraction f and p workers, speedup ≤ 1/(f + (1 − f)/p). As p grows it approaches 1/f.
26. **Amdahl against Gustafson?** Amdahl fixes the problem size. Gustafson lets the problem grow with p. Our R×T sweep is strong scaling (fixed size). The scale-18 check changes size at fixed worker counts, so it is not a weak-scaling study.
27. **What is the Roofline model?** Attainable performance = min(peak compute, arithmetic intensity × memory bandwidth). The ridge point is where the two limits meet.
28. **Why no Roofline for Components and Triangles?** They do almost no floating-point work; they compare and copy integers. We use the communication model and Amdahl bound instead.
29. **How can GAP beat the DRAM roof?** The roof assumes data comes from main memory. At scale 16 the working set fits in the 16 MiB L3.
30. **What is Karp–Flatt for?** It estimates the serial fraction from measured speedup: e = (1/S − 1/p)/(1 − 1/p). It includes overhead such as synchronization, not only truly serial code.

#### B. Parallel design, dependencies and optimization

31. **What type of parallelism is this?** Data parallelism on a MIMD machine in SPMD style: every rank runs the same program on its own rows, and threads split those rows.
32. **Why a hybrid instead of pure MPI?** Threads in a rank share one copy of the gathered data and send no messages among themselves. Fewer ranks means less traffic.
33. **Where are the loop-carried dependencies?** Between iterations or rounds. PageRank and Components read the previous round's values, so the vertices within one round are independent. Triangle rows are independent; only the count is combined.
34. **Jacobi against Gauss–Seidel?** Jacobi reads only last round's values: deterministic and race-free, but it may need more rounds. Gauss–Seidel uses fresh values immediately and often converges faster, but results depend on ordering.
35. **Why a reduction, not `critical` or `atomic`?** Each thread sums privately and the results are combined once at the end, so threads don't contend on every update.
36. **Why static scheduling in PageRank but dynamic in Components and Triangles?** Row costs vary. Triangles uses chunks of 64 and Components 256. PageRank uses static for low overhead; on skewed graphs it can leave threads unbalanced.
37. **What synchronizes the ranks?** The collectives. Every rank must call them in the same order. The fused Allreduce also makes all ranks stop in the same iteration.
38. **Can your code deadlock?** It uses collectives, with no hand-matched send/receive pairs. All ranks take the same branches because the stop decision comes from an Allreduce.
39. **Why `Allgatherv` and `Alltoallv`, not the plain versions?** Ranks send different amounts: block sizes and request lists differ.
40. **What does not scale in memory?** Each rank keeps arrays with one entry per vertex (labels, gathered contributions), and rank 0 loads the whole graph.
41. **What is your own contribution beyond the paper?** The hybrid MPI+OpenMP versions of three kernels, the fused reduction, subscription-based label exchange, one-time remote row fetch with adaptive intersection, the GAP patches, and the analysis.

#### C. Correctness: do these on paper

| Fixture | Graph | PageRank | Components | Triangles |
|---|---|---|---|---|
| [cycle](data/cycle.txt) | 0→1→2→0 | 1/3 each | 1 | 1 |
| [dangling](data/dangling.txt) | 0→1 | 0.3509, 0.6491 | 1 | 0 |
| [isolated](data/isolated.txt) | 0↔1, 2→2, vertex 3 alone | 20/63 for 0, 1, 2; 1/21 for 3 | 3 | 0 |
| [triangles](data/triangles.txt) | edges listed in section 2 | not needed | 3 | 2 |
| [triangle_skew](data/triangle_skew.txt) | 0→1…10, 1→10, vertex 11 alone | 0 and 11: 0.0726; 1–9: 0.0788; 10: 0.1457 | 2 | 1 |

- **PageRank by hand:** let D be the total rank of vertices with no out-edges, and b = 0.15/n + 0.85 D/n. Then r(v) = b + 0.85 Σ r(u)/out(u) over edges u→v. Write every rank in terms of b and use "ranks sum to 1".
- **Components by hand:** ignore direction. Each vertex starts with its own number and repeatedly takes the smallest label among itself and its neighbors.
- **Triangles by hand:** ignore direction and self-loops. List each vertex's higher-numbered neighbors; for each v in u's list, count later entries of u's list that are in v's list.

42. **Walk through `dangling`.** Vertex 1 is dangling. r0 = b and r1 = 1.85 b, so b = 1/2.85.
43. **Why is `triangle_skew` there?** Row 0 has 10 higher neighbors and row 1 has one, so the intersection is very uneven and the adaptive code binary-searches.
44. **How do you compare floating-point answers?** Not bit for bit. The ranks must sum to 1, differ from the serial reference by at most 1e-6 in L1, and have a push residual below 1e-4.
45. **Components and triangle checks?** Exact: identical labels from union-find, and an identical triangle count.
46. **Which edge cases?** Dangling and isolated vertices, self-loops, duplicate edges, empty rank partitions and skewed rows. A graph with zero vertices is rejected.
47. **Does passing tests prove there are no races?** No. We argue it from the design and repeated runs. We did not run a race detector.

#### D. Performance method and analysis

48. **Why medians and IQR?** A single slow trial moves a mean a lot but barely moves a median. The IQR shows spread.
49. **Why a warm-up and a reversed second block?** The warm-up removes first-run effects such as cold caches and new connections. Reversing the order reduces bias from drift during a session.
50. **Which time do you compare with GAP?** Solve time. GAP's timer excludes loading and building the graph. Our setup is timed and reported separately, and it is large for Components.
51. **Speedup and efficiency, as you define them?** S = stock GAP's 1-thread median ÷ our time, and E = S/p. This measures cost against the baseline, not self-scaling.
52. **How can efficiency exceed 100%?** The reference is GAP at 1 thread. Where our code with one core per worker is faster than that reference, S can exceed p (up to 107% at 1×2).
53. **What is IPC and what does a low value mean?** Instructions per cycle. Low values with many cache misses mean the cores are waiting for memory.
54. **What is libgomp time?** Time inside the OpenMP runtime, mostly synchronization and scheduling.
55. **Sampling against counters?** Sampling shows where time goes by line. Counters give totals such as cycles and misses.
56. **Biggest bottleneck per kernel in your code?** PageRank: the Allgatherv. Components: serial setup, then waiting in the exchange. Triangles: counting itself dominates solve time; imbalance shows up as waiting.
57. **Would real separate machines help or hurt?** Each node would add cores and memory bandwidth, but messages would cross a real network. We did not measure it.

#### E. Report, reproducibility and disclosure

58. **How does someone reproduce your results?** README and the Reproduce section of the report: build the cluster image, generate and checksum the inputs, run the runner scripts, then `python3 scripts/check_report.py`.
59. **How do you know the report numbers match the data?** `check_report.py` recomputes the tables from the CSVs and fails on a mismatch.
60. **Which libraries and sources?** GAP v1.0 under its license, Open MPI, OpenMP, Docker; VEBO as related work.
61. **What did AI do?** Codex and Claude Code assisted with implementation, benchmark automation, verification, and report and slide preparation. If asked about a specific file or script, answer truthfully about how it was written, then show that you understand it.

#### F. Demo and individual readiness

62. **Show correctness live.** Run demo steps 2–4 and compare with the hand-worked answers above.
63. **Show the baseline on the same input.** Point to report Table 4: stock GAP passes its verifier on the cycle. We don't run GAP live.
64. **Show a profiling result.** Open [raw/hot_line_pr_gap_kron_65536.txt](results/gap_v1_profile/raw/hot_line_pr_gap_kron_65536.txt) and point at pr.cc:49.
65. **What did you personally do?** Answer from the table below.
66. **What would you change with two more weeks?** Distributed graph loading, edge-balanced rank partitions, a race-detector run, and a test on separate machines.

| Member | Tasks I did | File I can explain line by line | Result I can defend |
|---|---|---|---|
| Raahim Ibrar | Wrote the code; ran everything on their machine; report and slides (shared) | (fill in) | (fill in) |
| Talal Shahid | Made and ran the benchmarks; report and slides (shared) | (fill in) | (fill in) |
| Ibrahim Babar | Correctness checks, edge cases and testing; report and slides (shared) | (fill in) | (fill in) |

Each member fills in only what they really did. An agent helping a teammate must not invent entries.

## 7. Self-assessment marks and how to defend them

Our self-assessment total is **65.5 / 70**. For each item, this section says why we claimed full marks or why we cut them. Every full mark points to evidence in the repository that can be opened during the viva. Every cut names a real gap. Admit the gap if asked; don't argue for more. "Report §n" means a section of [REPORT.md](REPORT.md).

### A. Problem and baseline (10 / 10)

| Item | Mark | Why full / why cut |
|---|---|---|
| A1 Baseline reproduced | 3/3 | **Full.** Stock GAP v1.0 (`e767504`, the release the paper cites) is built from source with the same flags as our code, and every run passes GAP's own verifier (148 configurations). Evidence: Report §2, [results/gap_v1/summary.csv](results/gap_v1/summary.csv), [GAP_V1.md](GAP_V1.md). |
| A2 Scope | 3/3 | **Full.** We implemented 3 of GAP's 6 kernels (PageRank, Components, Triangles). Report §1 states that BFS, SSSP and BC are out of scope. If asked why: these three stress different access patterns (gather, label propagation, set intersection), which was enough for a hybrid study in one semester. |
| A3 Theory | 4/4 | **Full.** Every kernel now has a cost model. Report §4: complexities (O(n + m) per PageRank iteration and per SV round, O(m^1.5) for Triangles with degree ordering) and a PageRank Roofline (m + 5n flops over 8m + 32n bytes = 0.13 flop/byte, ridge point about 26). Report §6: a communication-cost model for all three kernels (bytes per iteration or round as a function of R, from the graph), checked byte-for-byte against the PMPI profile, and an Amdahl bound from the one-rank setup share that every multi-rank point respects. If pushed: the Roofline itself is PageRank only, because Components and Triangles do almost no floating-point work; for them the cost model and Amdahl bound are the right theory.

### B. Parallel design and implementation (17.5 / 20)

| Item | Mark | Why full / why cut |
|---|---|---|
| B1 Decomposition | 4.5/5 | **Why high:** ranks own contiguous blocks of CSR rows. Threads split each rank's rows. Only the main thread makes MPI calls (FUNNELED). Each kernel's thread role is spelled out (Report §3, section 3 here). **Why not 5:** rows are split by equal vertex counts, not equal edge work, so skewed Kron graphs can leave ranks unbalanced. We used edge-balanced splitting only in the GAP patches, not across MPI ranks. |
| B2 Working hybrid | 6.5/7 | **Why high:** all three hybrids run at every R×T configuration (1×2, 2×2, 4×2, 2×4) and at scale 18. All 48 main configurations and every timed trial are verified. **Why not 7:** the hybrids never beat stock GAP at 8 workers on this one PC (GAP is 3–20× faster at 4×2), so as implementations they are correct but not competitive. |
| B3 Synchronization | 3.5/4 | **Why high:** there are no MPI calls inside parallel regions. Components double-buffers labels, so no element is written by two threads and no atomics are needed. Per-thread change lists and OpenMP reductions handle the shared totals, and 420 repeated Components solves gave the same answer and round count every time. **Why not 4:** the argument is by design plus repetition. We never ran a race detector (ThreadSanitizer or Helgrind). The patched GAP Components also keeps GAP's original unsynchronized hooking writes unchanged, which are benign by design in GAP. |
| B4 Optimization | 3/4 | **Why 3:** threads beat extra ranks at equal cores for PageRank (1.18–2.01×) and Triangles (1.10–1.55×). PageRank fuses two collectives into one, and Triangles fetches each remote row only once. The Triangles patch to GAP is faster in 14 of 16 configurations. **Why not 4:** the patched GAP gains are small (geomeans 1.010–1.033). PageRank v2 still fails our own 0.90× rule, and the Components patch is neutral. |

### C. Correctness (9.5 / 10)

| Item | Mark | Why full / why cut |
|---|---|---|
| C1 Small, hand-checkable cases | 3.5/4 | **Why high:** the cycle and triangles fixtures are worked out by hand in Report §5 (Table 4 there) and shown live in the demo. **Why not 4:** the hand-checked set is small, two fixtures in the report. The dangling, isolated and skew fixtures are checked by the serial solver rather than worked through in the report. |
| C2 Validation against a reference | 4/4 | **Full.** Two independent references: GAP's own verifiers for stock and patched GAP, and our independent serial solvers (push PageRank, union-find, exact triangle count) for every MPI and hybrid run. Every timed hybrid trial is verified; nothing is spot-checked only. |
| C3 Edge cases | 2/2 | **Full.** The fixtures cover a dangling vertex ([dangling.txt](data/dangling.txt)), isolated vertices ([isolated.txt](data/isolated.txt)), skewed rows ([triangle_skew.txt](data/triangle_skew.txt)), ranks with empty partitions (4 ranks on a 3-vertex cycle), and self-loops and duplicate edges ([triangles.txt](data/triangles.txt) has both; the loader removes duplicates and keeps self-loops). Limitations are listed in Report §8. |

### D. Performance evaluation (10 / 10)

| Item | Mark | Why full / why cut |
|---|---|---|
| D1 Setup reported | 2/2 | **Full.** Report §6 gives the CPU (Ryzen 9 6900HX, 8C/16T), RAM, WSL/Docker, GCC 13.3, Open MPI 4.1.6, flags, graph sizes and the protocol (2 blocks × 8 trials, warm-ups discarded, order reversed, medians with IQRs). |
| D2 Profiling | 3/3 | **Full.** Two profiles. Stock GAP: Linux perf gives the hot source lines, OpenMP runtime share, IPC and cache-miss rates (Report Table 3, deck slide 6). Our own MPI and hybrid code: a PMPI interposition profiler in the repo, like mpiP ([scripts/mpi_profile.cpp](scripts/mpi_profile.cpp)), records time and bytes per collective and per phase for every rank (Report Table 5, deck slide 7, [results/gap_v1_mpi_profile](results/gap_v1_mpi_profile/)). If pushed: it is a lightweight custom profiler, not mpiP or Score-P themselves, and it does not trace individual messages over time.
| D3 Speedup and scaling | 3/3 | **Full.** Equal-cores table, R×T sweep against GAP at equal workers, parallel efficiency, patched versus stock GAP at 1–8 threads, and a scale-18 check. `check_report.py` recomputes every table from the raw trials. |
| D4 Bottleneck analysis | 2/2 | **Full.** The Roofline puts PageRank's 0.13 flop/byte against a STREAM-measured 28.7 GB/s (a DRAM roof of 3.7 GFLOP/s). It explains why scale 16 beats that roof (the graph fits the 16 MiB L3) and scale 18 drops (cache misses 3–4% → 23–47%). Components' bottleneck is shown three ways: a fifth of its samples in libgomp, the highest Karp–Flatt serial fraction (0.07–0.14), and setup at 88–91% of its total time at scale 18. |

### E. Documentation (10 / 10)

| Item | Mark | Why full / why cut |
|---|---|---|
| E1 Report | 4/4 | **Full.** 6 body pages plus references, covering design, theory, profiling and Roofline, correctness, method, results, limitations and AI disclosure. Every number is checked against the CSVs by `scripts/check_report.py`. |
| E2 Reproducibility | 3/3 | **Full.** README run instructions, scripted runners (benchmark, hybrid, scale 18, profile), input manifests with sha256, raw trials checked in, `check_report.py`. |
| E3 Presentation materials | 3/3 | **Full.** 9-slide deck with speaker notes and timings, references, and AI assistance disclosed in the report, README and deck. |

### F. Demo and viva (8.5 / 10)

| Item | Mark | Why full / why cut |
|---|---|---|
| F1 Builds and runs | 2/2 | **Full.** The cluster image builds from the current source, and the demo dry run passed with the expected output (section 2). |
| F2 Live demo | 1.5/2 | **Why high:** a live 4-container MPI smoke test and the three hybrid kernels at 4×2 on hand-checkable inputs, each self-verifying. **Why not 2:** we don't run stock GAP or a timed benchmark live (each takes minutes), so performance claims come from the recorded CSVs, not from the demo. |
| F3 Explaining results | 2/2 | **Full.** Every member should be able to give the headline results (section 5) and the profiling and Roofline story (section 4 and deck slides 6–7). |
| F4 Viva answers | 3/4 | **Why 3:** questions 1–66 in section 6 are prepared. **Why not 4:** this mark depends on each member's answers. Individual contributions are not recorded per member in the report, and the git history is mostly one author. Each member should be ready to explain the parts they worked on. |

### If the examiner pushes on a cut mark

- **"Why are you slower than GAP?"** That's B2. Agree, then explain: no messages, no setup phase, shared memory, and our 4 containers share one PC over TCP. Point to the scale-18 check, where PageRank's gap narrows.
- **"Did you check for races?"** That's B3. Explain double buffering and the 420 repeated solves, and admit that no race detector was run.
- **"Did you profile your own code?"** Yes (D2). Our PMPI profiler times every collective on every rank: PageRank spends 45–77% of its solve in MPI (mostly Allgatherv), Components 12–26%, Triangles 2–22%. If asked why not mpiP or Score-P: installing them in the cluster image would change it; the PMPI library uses the same technique in under 200 lines.
- **"Who did what?"** That's F4. Answer honestly for yourself; the report has no per-member table.

## 8. Prep checklist

- [ ] Do a demo dry run on the project PC; every expected output in section 2 matches.
- [ ] `python3 scripts/check_report.py` prints four PASS lines.
- [ ] Each member can explain one kernel from the code (section 3) and answer questions 1–6 without notes.
- [ ] Each member knows the headline numbers in section 5 and where each comes from.
- [ ] One member can explain the profile and Roofline (Table 3 and the paragraph after it) and open the CSVs.
- [ ] Each member works the five fixtures on paper and fills in their row of the contribution table (section 6).
- [ ] Each member has read section 7 and can say why each mark was cut.
- [ ] One member can explain the communication model, the MPI profile and the Amdahl bound (report §6, Table 5; section 4 here).
- [ ] Open the deck at [docs/defense/Noxans_Final_Defense.pdf](docs/defense/Noxans_Final_Defense.pdf) and the report at [REPORT.md](REPORT.md) before the viva starts.
