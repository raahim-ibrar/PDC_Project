# Team Noxans project guide

CS-3006 · Section B · Paper 5 · [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619)

## What we built

The performance baseline is the authors' **unmodified GAP v1.0** at commit `e767504`. We built and ran its OpenMP executables `pr`, `cc`, and `tc`. We then applied our [patch](experiments/gap_v1/kernels.patch) to a second copy and measured both builds on the same graphs at the same thread counts. The serial implementations are used for correctness checks. [GAP v1.0 source](https://github.com/sbeamer/gapbs/commit/e767504cd438e4e9fb53adc892af5d156556df22)

| Kernel | What the direct OpenMP patch changes | What our MPI code does |
|---|---|---|
| PageRank | Replaces dynamic chunks of 64 vertices in the pull loop with contiguous ranges weighted by vertices and incoming edges. One OpenMP team handles both steps in a round, with a barrier before the pull step. | Each rank computes its own rows and exchanges rank contributions. One global reduction combines the convergence error and the next round's dangling mass. |
| Weakly Connected Components | Balances the Shiloach–Vishkin hooking loop by outgoing edges as well as vertex count. GAP's hooking and path compression still do the work. | Each rank propagates minimum component labels and sends changed labels to the ranks that requested them. |
| Triangle Counting | Uses binary search for an intersection when one eligible neighbor prefix is at least eight times longer. Similar-sized prefixes use GAP's scan. | Each rank requests the remote neighbor rows it needs, counts its share of the triangles, and contributes to the final sum. |

The MPI solvers are our separate implementations of the three graph problems. Each rank owns a slice of the graph's compressed sparse row (CSR) representation. The Docker setup runs one rank per container on a single physical machine.

## Run the project

Use a Linux terminal or Ubuntu under WSL with Git, Docker Engine, Docker Compose v2, and Python 3.11 or newer. Run the commands from the repository root. On the project PC, the dedicated cluster runs in the `Noxans-MPI` WSL distro with its existing workspace at `/mnt/d/Noxans-MPI`. The Visual Studio build is available for the original PageRank demo. [Cluster setup](cluster/README.md) · [Visual Studio build](README.md#windows-pagerank-build-and-demo)

```sh
git clone --branch syllabus-tuning https://github.com/raahim-ibrar/PDC_Project.git
cd PDC_Project
docker compose -f cluster/compose.yaml build node1
docker compose -f cluster/compose.yaml up -d --no-build --pull never --wait
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4
python3 scripts/benchmark_cluster.py --verify-only
```

The smoke test prints four distinct container hostnames and `MPI_Allreduce sum = 10 (PASS)`. The verification script then runs the small graph fixtures through the project solvers. Those fixtures are checked into the repo, so this step works without generating the benchmark graphs.

### Three commands for a demo

```sh
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench pr /data/cycle.txt mpi-fused 4 1
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench cc /data/triangles.txt mpi-sparse 4 1
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench tc /data/triangles.txt mpi-adaptive 4 1
```

Each command requests one measured trial and prints CSV. The PageRank cycle has three equal scores and a residual near zero. Check `result_count` for **3 components** and **2 triangles**. Stop the containers after the demo.

```sh
docker compose -f cluster/compose.yaml stop
```

## Reproduce the report's benchmarks

The final comparison uses four official GAP-generated Kron and Urand inputs at scales 14 and 16. The runner expects the four `data/gap_*.el` and `data/gap_*.txt` pairs and checks their hashes against the manifests. They are already generated in the project machine's cluster workspace. On a fresh clone, follow the input preparation in the earlier reproduction guide. Run that historical experiment in a fresh or disposable checkout because it rewrites `results/gap_reference/`. [Input preparation](GAP_COMPARISON.md#reproduction)

Once the graph pairs are present and the image is built, run this block from the checkout root with `curl` available. On the project PC, you can also run it from the dedicated cluster workspace by using the path to `scripts/run_gap_v1.sh` in your checkout.

```sh
curl -fL https://codeload.github.com/sbeamer/gapbs/tar.gz/e767504cd438e4e9fb53adc892af5d156556df22 -o gap-v1-source.tar.gz
sh scripts/run_gap_v1.sh gap-v1-source.tar.gz --verify-only
sh scripts/run_gap_v1.sh gap-v1-source.tar.gz --results results/gap_v1_reproduction
```

The first run builds stock and patched GAP, checks fixtures and the first Kron input, and verifies the MPI launch. The full run covers 1, 2, 4, and 8 OpenMP threads and 1, 2, and 4 MPI ranks. Both runs stop their containers when finished. The full run saves the input manifest, correctness checks, raw timings, and summary CSVs.

## What to say about the results

- Our strongest speedups that repeated in both measurement blocks were **1.17× for PageRank**, **1.06× for Connected Components**, and **1.14× for Triangle Counting**. Each came from a particular graph and thread count. Some cases slowed down. Compare stock and patched medians at the same thread count.
- The OpenMP timer includes the patch's setup and excludes graph loading and verification. MPI also includes graph preparation, partitioning, and communication. The report shows MPI scaling relative to one MPI rank.
- The Connected Components patch inherits GAP's unsynchronized parent updates. Its verification passed on the tested inputs.

Read the [final report](REPORT.md) for the explanation of the experiments and the [GAP v1.0 study](GAP_V1.md) for the protocol and results. The [summary CSV](results/gap_v1/summary.csv) has medians and speedups for all configurations.

## Where to look in the code

- [Direct changes to GAP](experiments/gap_v1/kernels.patch) and [build runner](scripts/run_gap_v1.sh)
- [MPI solvers](PDC_Project/distributed.hpp) and [command-line driver and verification](PDC_Project/graphbench.cpp)
- [Cluster services](cluster/compose.yaml) and [fixture verification](scripts/benchmark_cluster.py)
