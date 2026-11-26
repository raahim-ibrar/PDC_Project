# Noxans MPI cluster

The cluster uses four Linux containers on one physical PC. All four use `noxans-mpi:local` and communicate on a private Compose bridge. On the project PC, the dedicated `Noxans-MPI` WSL distro and its Docker data are stored in `D:\Noxans-MPI\wsl\ext4.vhdx`.

On the project PC, open the dedicated distro from PowerShell.

```powershell
wsl -d Noxans-MPI -u root --cd /mnt/d/Noxans-MPI
```

From the repository root in Linux with Docker Engine and Compose v2, run the following.

```sh
docker compose -f cluster/compose.yaml build node1
docker compose -f cluster/compose.yaml up -d --no-build --pull never --wait
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4
python3 scripts/benchmark_cluster.py --verify-only
```

The smoke test checks four distinct container hostnames and an `MPI_Allreduce` sum of 10. The kernel checks cover dangling and isolated vertices, empty partitions, weak connectivity, and triangles with duplicate or self-loop input edges.

## Run a kernel

```sh
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench pr /data/dangling.txt mpi-balanced 4 1
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench cc /data/triangles.txt mpi-sparse 4 1
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench tc /data/triangle_skew.txt mpi-adaptive 4 1
```

The arguments are kernel, graph file, backend, worker count and optional measured trials (default 16). The connected-components demo returns three components. The skewed triangle fixture returns one triangle and exercises the binary-search branch. To run one of these kernels with OpenMP, call `/opt/noxans/graphbench` directly with backend `omp`. Only rank 0 reads an MPI run's graph.

| Kernel | Additional backends |
|---|---|
| `pr` | `omp-balanced`, `omp-dynamic16384`, `omp-dynamic256`, `mpi-balanced` |
| `cc` | `mpi-sparse` sends changed labels to ranks that requested them |
| `tc` | `omp-adaptive` and `mpi-adaptive` switch from merge to binary search when one list is at least eight times longer |

For CC, `label_payload_ints` counts the logical per-round integer payload delivered to peers. Each full-vector label counts once per receiving rank. Each sparse update carries a vertex ID and a label. This excludes subscription setup, collective metadata and the final gather. The runtime includes those costs.

To reproduce the experiment, run `python3 scripts/generate_gap.py`, then `python3 scripts/benchmark_cluster.py --results results/reproduction`. Each configuration uses one warm-up and 16 measured trials. The script writes trial and summary CSVs. Use `docker compose -f cluster/compose.yaml stop` to stop the four containers.

To build natively on Linux with a C++20 compiler, CMake, OpenMP and Open MPI development headers, run `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` and `cmake --build build`.
