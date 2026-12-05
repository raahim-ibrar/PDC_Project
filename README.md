# Noxans | Three GAP graph kernels

CS-3006, Section B, Paper 5. Raahim Ibrar (23i-0612), Talal Shahid (23i-0594), and Ibrahim Babar (23i-0040).

## Individual contributions

| Member | Contribution |
|---|---|
| Raahim Ibrar | Wrote the code; all runs were on Raahim's machine. |
| Talal Shahid | Made and ran the benchmarks. |
| Ibrahim Babar | Checked correctness, including edge cases and testing. |

The report and slides were a collaborative effort.

## Overview

We use the paper’s unmodified GAP v1.0 OpenMP code as the performance baseline for both contributions. The main contribution is a hybrid MPI+OpenMP implementation of the three kernels in [distributed.hpp](PDC_Project/distributed.hpp), run through [graphbench.cpp](PDC_Project/graphbench.cpp) across four Docker containers on one PC. MPI ranks own contiguous CSR rows, an OpenMP team inside each rank processes them, and only the main thread calls MPI (`MPI_THREAD_FUNNELED`). The secondary contribution is the [OpenMP patch](experiments/gap_v1/kernels.patch) to GAP's own kernels. The independent serial solvers verify results.

| Kernel | Hybrid MPI+OpenMP backend (one thread per rank gives the R×1 version) | Change to GAP v1.0 |
|---|---|---|
| PageRank (`pr`) | `mpi-fused-hybrid`: gather rank contributions, then threads pull owned rows with a reduction on the error and dangling mass. R×1: `mpi-fused`. | Four edge-balanced pull ranges per thread (`GAP_PR_RANGES_PER_THREAD`), handed out with `schedule(dynamic, 1)`. |
| Weakly Connected Components (`cc`) | `mpi-sparse-hybrid`: threads read the previous round's labels and write a separate next-label array, record changed vertices per thread, and the main thread sends changes to subscribing ranks. R×1: `mpi-sparse`. | Balance the row scans in Shiloach–Vishkin root hooking. |
| Triangle Counting (`tc`) | `mpi-adaptive-hybrid`: fetch remote forward rows once, then threads count rows with `schedule(dynamic, 64)` and a reduction. R×1: `mpi-adaptive`. | Cache eligible neighbor prefixes and use binary search for highly unequal prefixes. |

The hybrid team size follows `OMP_NUM_THREADS`. This includes `mpi-fused-hybrid`, which previously fixed two threads per rank: set `OMP_NUM_THREADS=2` to reproduce its archived two-thread results. The older `mpi-degree-hybrid` triangle variant keeps its fixed two threads.

See the [technical report](REPORT.md) for results and limitations, and [GAP_V1.md](GAP_V1.md) for the full experiment protocol.

## Dependencies and build

Use WSL 2 with Ubuntu 24.04 and Docker Engine with the Compose v2 plugin. The image is based on Ubuntu 24.04 and installs GCC/G++ 13.3, Open MPI 4.1.6 with its development headers, CMake, and SSH. The host scripts require Python 3.11 or newer. Git and curl are needed for a fresh checkout and the GAP source archives. Run the commands below from the repository root in Linux with the Docker daemon available.

On the project PC, the dedicated distro uses the engine and workspace on `D:\Noxans-MPI`. Open it from PowerShell with `wsl -d Noxans-MPI -u root --cd /mnt/d/Noxans-MPI` and use its Docker Engine for the project.

```sh
unset DOCKER_HOST DOCKER_CONTEXT
docker compose -f cluster/compose.yaml build node1
docker compose -f cluster/compose.yaml up -d --no-build --pull never --wait
```

The first command using Compose builds the shared image and its C++20 MPI executable. For a native Linux build with GCC, OpenMP, Open MPI development headers, and CMake installed, use:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

For the timed comparison, the [GAP runner](scripts/run_gap_v1.sh) applies the patch to a copy of the pinned source and compiles both copies in the container. These are the build commands it uses for the main binaries:

```sh
make -C "$stage/stock" -j2 'CXX_FLAGS=-std=c++11 -O3 -march=native -fopenmp' pr cc tc
make -C "$stage/patched" -j2 'CXX_FLAGS=-std=c++11 -O3 -march=native -fopenmp' pr cc tc
mpicxx -std=c++20 -O3 -march=native -fopenmp "$stage/noxans/graphbench.cpp" -o "$stage/graphbench"
```

Here `stage` is the temporary build directory created by the runner. The runner also compiles the equal-vertex PageRank control with `-DGAP_EQUAL_VERTEX_RANGES`.

## Smoke test and fixtures

With the cluster running, launch one rank per container. The smoke test prints four distinct hostnames and an MPI reduction sum of 10. Then run the three small fixtures and the full correctness suite:

```sh
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench pr /data/cycle.txt mpi-fused 4 1
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench cc /data/triangles.txt mpi-sparse 4 1
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 /opt/noxans/graphbench tc /data/triangles.txt mpi-adaptive 4 1
python3 scripts/benchmark_cluster.py --verify-only
```

The hybrid backends take the per-rank thread count from the environment. These run the same three fixtures with 4 ranks × 2 threads:

```sh
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench pr /data/cycle.txt mpi-fused-hybrid 4 1
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench cc /data/triangles.txt mpi-sparse-hybrid 4 1
docker compose -f cluster/compose.yaml exec -T -u mpi node1 /opt/noxans/run-mpi 4 env OMP_NUM_THREADS=2 /opt/noxans/graphbench tc /data/triangles.txt mpi-adaptive-hybrid 4 1
```

`benchmark_cluster.py --verify-only` also runs every hybrid backend at 1, 2 and 4 ranks with 1 and 2 threads. Pass `--app PATH` to check a graphbench build other than the one in the image.

| Run | Expected answer | Field to check in the CSV output |
|---|---|---|
| PR on [cycle.txt](data/cycle.txt) | The three vertices each have PageRank 1/3. | `residual` is zero or within the verifier tolerance. The CLI emits the residual instead of individual scores. |
| CC on [triangles.txt](data/triangles.txt) | Three components: `{0,1,2,3}`, `{4,5}`, and `{6}`. | `result_count=3` |
| TC on [triangles.txt](data/triangles.txt) | Two triangles: `{0,1,2}` and `{0,1,3}`. | `result_count=2` |

Each fixture command prints a CSV header and one verified trial row. A failed check exits nonzero. The arguments after `graphbench` are kernel, graph file, backend, workers, and optional trial count (default 16). The worker count must match the rank count passed to `run-mpi`. Successful verification also prints `PASS` for each fixture in the Python suite. Stop the cluster with `docker compose -f cluster/compose.yaml stop`.

### Input and timing fields

Noxans text inputs start with `vertex_count edge_count`, followed by that many directed `source destination` pairs. IDs are integers from 0 to `vertex_count - 1`, and the header preserves isolated vertices. The loader removes duplicate arcs. PageRank uses edge direction, keeps self-loops, and redistributes dangling rank uniformly. CC and TC use the simple undirected projection. GAP reads a headerless `.el` edge list and the runner passes `-s` to symmetrize it. The timed inputs are paired `.el` and `.txt` files with identical arcs and no isolates.

MPI reports `setup_ms` for preparation and distribution, `solve_ms` for kernel work and communication, and `total_ms` for both phases and their synchronization. Use `solve_ms` for the kernel comparison with GAP. GAP’s built-in timer excludes graph loading and verification.

## Reproduce the paper comparison

In a fresh checkout, build and start the cluster as above and generate the four input pairs with the exact revision of GAP’s converter used in the study. In the dedicated project workspace, you can skip generation if the input pairs and manifests are already present. The runner checks their hashes.

```sh
curl -fL https://codeload.github.com/sbeamer/gapbs/tar.gz/941462c7c42e786e4e006a9211b0576ef78d23f7 -o /tmp/noxans-gap-converter.tar.gz
docker compose -f cluster/compose.yaml exec -T node1 mkdir -p /tmp/noxans-gapbs
docker compose -f cluster/compose.yaml exec -T node1 tar -xzf - --strip-components=1 -C /tmp/noxans-gapbs < /tmp/noxans-gap-converter.tar.gz
docker compose -f cluster/compose.yaml exec -T node1 make -C /tmp/noxans-gapbs -j2 'CXX_FLAGS=-std=c++11 -O3 -march=native -fopenmp' converter
PYTHONPATH=scripts python3 - <<'PY'
from benchmark_gap import generate

for scale in (14, 16):
    for family in ("kron", "urand"):
        print(generate(family, scale))
PY
```

Download the paper’s v1.0 baseline archive. The first run builds and verifies the programs. The next commands reproduce the full matrix, the MPI phase-timing repeat (the R×1 points), and the PageRank-only re-run of the current patch, each in a separate output folder.

```sh
curl -fL https://codeload.github.com/sbeamer/gapbs/tar.gz/e767504cd438e4e9fb53adc892af5d156556df22 -o /tmp/noxans-gap-v1.tar.gz
sh scripts/run_gap_v1.sh /tmp/noxans-gap-v1.tar.gz --verify-only
sh scripts/run_gap_v1.sh /tmp/noxans-gap-v1.tar.gz --results results/gap_v1_reproduction
sh scripts/run_gap_v1.sh /tmp/noxans-gap-v1.tar.gz --mpi-only --results results/gap_v1_mpi_phases_reproduction
sh scripts/run_gap_v1.sh /tmp/noxans-gap-v1.tar.gz --kernels pr --no-mpi --results results/gap_v1_pr_overdecomp_reproduction
```

`--kernels` takes a comma-separated subset of `pr,cc,tc` and `--no-mpi` skips the MPI runs.

The [hybrid runner](scripts/run_gap_v1_hybrid.sh) compiles graphbench from this checkout into a temporary folder on all four nodes, so the installed image is left unchanged. It runs the fixture suite, checks all four inputs at every configuration, repeats the 4×2 Components hybrid five times per graph, then times 1×2, 2×2, 4×2 and 2×4 (ranks × threads) with two blocks of eight trials:

```sh
sh scripts/run_gap_v1_hybrid.sh --verify-only
sh scripts/run_gap_v1_hybrid.sh --results results/gap_v1_hybrid_reproduction
```

The supplementary scale-18 check uses Kron and Urand inputs at scale 18. These inputs are generated, not included. [generate_gap_scale18.py](scripts/generate_gap_scale18.py) builds them with the same converter (`941462c`, built in node1 at `/tmp/noxans-gapbs`) and pipeline as the main inputs. It records them in their own manifest, [results/gap_v1_scale18/inputs.csv](results/gap_v1_scale18/inputs.csv), which holds each edge list's sha256, so the `results/gap_reference/` manifest is unchanged. The [scale-18 runner](scripts/run_gap_v1_scale18.sh) checks those hashes, verifies all three kernels with stock GAP's verifier and with the hybrid at 4×2. It then times stock GAP at 4 and 8 threads, the hybrid at 2×2, 4×2 and 2×4, and the R×1 backends at 4 ranks, with the same two blocks of eight trials. It writes to `results/gap_v1_scale18/`, so run it in a separate checkout to keep the checked-in results:

```sh
PYTHONPATH=scripts python3 scripts/generate_gap_scale18.py --manifest results/gap_v1_scale18/inputs.csv
sh scripts/run_gap_v1_scale18.sh /tmp/noxans-gap-v1.tar.gz --verify-only
sh scripts/run_gap_v1_scale18.sh /tmp/noxans-gap-v1.tar.gz
```

Run from the workspace containing `cluster/`, `data/`, and the `results/gap_reference/` manifests. If the checkout lives elsewhere, give `run_gap_v1.sh` its absolute path in that checkout. The runner starts and stops the cluster each time. It writes input hashes, verification records, raw trials, and medians and IQRs. Both timed runs use two blocks of eight trials with one discarded warm-up per block. The MPI-only repeat uses the checked-in stock GAP medians. See [GAP_V1.md](GAP_V1.md) for settings, comparison formulas, and results. Run `python3 scripts/check_report.py` to check the report against the checked-in CSVs without running any benchmarks.

The stock GAP profile in the report (Table 3 and the Roofline paragraph) comes from [profile_gap_v1.sh](scripts/profile_gap_v1.sh). It runs stock GAP v1.0 at 8 threads under Linux perf in a throwaway privileged container from the cluster image, so perf can read hardware counters without changing the host or the image. It also measures memory bandwidth with [stream_triad.cpp](scripts/stream_triad.cpp). [analyze_gap_v1_profile.py](scripts/analyze_gap_v1_profile.py) turns the raw output into the CSVs in [results/gap_v1_profile](results/gap_v1_profile/). Kernel-only counters subtract a one-trial run from an n-trial run. The scale-18 inputs come from the generator above:

```sh
sh scripts/profile_gap_v1.sh /tmp/noxans-gap-v1.tar.gz /tmp/noxans-profile/raw
python3 scripts/analyze_gap_v1_profile.py
```

The analyzer reads `results/gap_v1_profile/raw/`, so copy a new run there in a separate checkout.

Report §6 models the bytes each MPI backend exchanges and profiles our own MPI and hybrid code. [model_comm_volume.py](scripts/model_comm_volume.py) computes, from the generated graphs, the bytes PageRank, Components and Triangles move between R equal row blocks, and writes [results/gap_v1_model](results/gap_v1_model/). [mpi_profile.cpp](scripts/mpi_profile.cpp) is a PMPI interposition library, like mpiP: loaded with `LD_PRELOAD`, it records time and bytes per MPI call and phase on every rank, skipping graphbench's warm-up trial. [profile_mpi_hybrid.sh](scripts/profile_mpi_hybrid.sh) builds graphbench and the library in a temporary stage on the four nodes and profiles 2×1, 4×1, 2×2 and 4×2 on the four main inputs. [analyze_mpi_profile.py](scripts/analyze_mpi_profile.py) writes [results/gap_v1_mpi_profile](results/gap_v1_mpi_profile/) and the Amdahl bounds. `check_report.py` checks that the measured bytes equal the model in every run.

```sh
python3 scripts/model_comm_volume.py data
sh /path/to/checkout/scripts/profile_mpi_hybrid.sh /tmp/noxans-mpiprof-raw
python3 scripts/analyze_mpi_profile.py
```

## Legacy

### Reproduce the original Windows PageRank experiment

The archived Windows-only demo uses Visual Studio with C++ v145. From a Developer PowerShell, build with `msbuild PDC_Project/PDC_Project.vcxproj /p:Configuration=Release /p:Platform=x64` and run `./PDC_Project/x64/Release/PDC_Project.exe` for the built-in cycle. The archived matrix uses [generate.py](scripts/generate.py), [benchmark.ps1](scripts/benchmark.ps1), and [summarize.py](scripts/summarize.py). The final three-kernel experiment uses the Linux workflow above.

## Attribution

Scott Beamer, Krste Asanović, and David A. Patterson supplied the reference kernels, graph definitions, and generators. We use [GAP v1.0 at e767504](https://github.com/sbeamer/gapbs/commit/e767504cd438e4e9fb53adc892af5d156556df22) under the [GAP license](experiments/gap_v1/LICENSE-GAP), and generated the Kron and Urand inputs with the converter at `941462c`. GAP’s legacy PageRank code informed the separately written Noxans implementation. [VEBO](https://arxiv.org/abs/1806.06576) is related work on balancing vertices and edges. Codex and Claude Code assisted with implementation, benchmark automation, verification, and report and slide preparation. The team reviewed the code, and every reported result comes from the recorded runs. [The GAP Benchmark Suite](https://arxiv.org/abs/1508.03619)
