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

Every command below starts with this prefix, shortened to `$X` here:
`docker compose -f cluster/compose.yaml exec -T -u mpi node1`

| # | What to run | What to point at |
|---|---|---|
| 1 | `$X /opt/noxans/run-mpi 4` | Four distinct container hostnames and `MPI_Allreduce sum = 10 (PASS)`. This proves 4 MPI ranks run in 4 containers. |
| 2 | `$X /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench pr /data/cycle.txt mpi-fused-hybrid 4 1` | PageRank at 4 ranks × 2 threads. `residual` is 0 and `iterations` is 1: the cycle 0→1→2→0 gives each vertex score 1/3. |
| 3 | `$X /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench cc /data/triangles.txt mpi-sparse-hybrid 4 1` | `result_count` = **3** components: {0,1,2,3}, {4,5} and {6}. |
| 4 | `$X /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench tc /data/triangles.txt mpi-adaptive-hybrid 4 1` | `result_count` = **2** triangles: (0,1,2) and (0,1,3). |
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

Afterwards, stop the cluster: `docker compose -f cluster/compose.yaml stop`.

**If the live demo fails:**
- show `results/gap_v1_hybrid/verification.csv` (48 PASS rows) and `results/gap_v1_scale18/verification.csv` (18 PASS rows);
- then run `python3 scripts/check_report.py` (plain Python, no Docker). It recomputes every report table from the CSVs and prints three PASS lines.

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

## 5. Numbers to know

R×T means R ranks × T threads per rank. All times are median solve times.

| Claim | Value | Source |
|---|---|---|
| Equal cores, 4×1 ÷ 2×2 (above 1 means threads win) | PageRank 1.18–2.01×, Triangles 1.10–1.55×, Components 0.81–1.02× | Report Table 4 |
| Threads beat the one-thread run at the same rank count | 45 of 48 configurations | Report section 8 |
| Beat stock GAP at equal workers | hybrids 5 of 48 (all at 1×2); R×1 points 5 of 36 | Report Table 5 |
| All 8 cores (4×2) against GAP at 8 threads | 0.05–0.37× | Report Table 5 |
| 2×4 against 4×2 at 8 workers | 2×4 faster for PageRank 4 of 4, Triangles 4 of 4, Components 0 of 4 | Report section 7c |
| Scale-18 check, GAP 8T ÷ 4×2 (scale 16 → 18) | PageRank 0.37→0.55× (Kron), 0.30→0.47× (Urand); Components and Triangles flat (0.05–0.24×) | Report Table 8, [results/gap_v1_scale18](results/gap_v1_scale18/summary.csv) |
| Scale 18: 2×2 against GAP at 4 threads, PageRank Kron | 1.17× (hybrid faster) | Report section 7f |
| Inputs | Kron/Urand at scales 14, 16 (main) and 18 (check); Kron 18 = 173,984 vertices / 7.61M arcs | Report Table 1 and section 7f |

## 6. Likely viva questions

1. **Why `MPI_THREAD_FUNNELED` rather than `MULTIPLE`?** All MPI calls happen on the main thread, outside parallel regions, after the implicit barrier. FUNNELED is enough and cheaper.
2. **How do you avoid races in the CC hybrid?** Double buffering (read old labels, write new ones) and per-thread change lists. No atomics are needed.
3. **Why do threads beat ranks for PageRank and Triangles but not Components?** Fewer ranks means smaller all-gathers (PageRank) and fewer remote row fetches (Triangles). Components is dominated by the per-round label exchange and by serial setup, and threads shorten neither.
4. **Why does GAP still win?** It sends no messages and has no setup phase. Our containers share one PC's cores and memory bandwidth, and they communicate over TCP.
5. **Is it just because your graphs are small?** No. At scale 18, PageRank's gap narrows because its gathered data grows with vertices while its compute grows with edges. The Components and Triangles ratios stay flat because their communication grows with the graph.
6. **Is the timing fair?** Setup (conversion and distribution) is inside the timer. Verification and printing are outside it. Each run uses 2 blocks × 8 trials with a discarded warm-up, and the block order is reversed in block 2. Each phase time is the maximum over ranks.
7. **How do you know the answers are right?**
   - GAP's own verifiers check its results.
   - graphbench checks every trial against an independent serial solver: push-style PageRank, union-find for CC, and brute force or serial counting for TC.
   - The 4×2 CC hybrid was repeated five times per graph with identical round counts.
8. **What does "fused" PageRank mean?** The error and the next dangling mass travel in one Allreduce, so an iteration needs 2 collectives instead of 3.
9. **Why did PageRank v1 get slower than GAP?** A static split by edge count can't adapt to uneven time per edge. v2 restored dynamic scheduling but still missed the 0.90× rule.
10. **What would you do next?** Run on real multi-node hardware; parallelize or distribute setup; send each rank only the PageRank contributions it needs instead of Allgatherv; consider SV for high-diameter graphs.
11. **Was AI used?** Yes: OpenAI Codex and Anthropic's Claude Code, as disclosed in the report and README. The team reviewed the code, and every number comes from recorded runs.

## 7. Prep checklist

- [ ] Do a demo dry run on the project PC; every expected output in section 2 matches.
- [ ] `python3 scripts/check_report.py` prints three PASS lines.
- [ ] Each member can explain one kernel from the code (section 3) and answer questions 1–6 without notes.
- [ ] Each member knows the headline numbers in section 5 and where each comes from.
- [ ] Open the deck at [docs/defense/Noxans_Final_Defense.pdf](docs/defense/Noxans_Final_Defense.pdf) and the report at [REPORT.md](REPORT.md) before the viva starts.
