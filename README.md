# Noxans | Three GAP graph kernels

CS-3006, Section B, Paper 5: The GAP Benchmark Suite.

Raahim Ibrar (23i-0612), Talal Shahid (23i-0594), Ibrahim Babar (23i-0040).

Start with the [team project guide](TEAM_CONTEXT.md) for the baseline, our contributions, and the quickest way to build and run the demos.

The Linux project runs synchronous pull PageRank, Weakly Connected Components and Triangle Counting with serial, OpenMP and MPI backends. The [cluster guide](cluster/README.md) provides the Docker demo, validation and benchmark commands. The [final report](REPORT.md) explains the measurements and their limits.

The [syllabus optimization study](OPTIMIZATION_STUDY.md) documents the later controlled comparisons of MPI reductions, CSR preparation, pointer jumping, degree ordering, scheduling, and SIMD.

The [GAP v1.0 baseline study](GAP_V1.md) compares the paper's unmodified `pr`, `cc`, and `tc` against direct OpenMP patches on identical inputs. It also measures the three Noxans MPI solvers on those graphs. The [earlier GAP comparison](GAP_COMPARISON.md) used a different upstream revision.

- **PageRank** compares four OpenMP schedules and two MPI partitioners. Work-balanced ranges use cumulative CSR work `v + offset[v]`.
- **Connected Components** propagates the minimum vertex ID along undirected edges. Compare full-vector MPI exchange with subscription-based exchange of changed boundary labels. Union-find independently checks the resulting labels.
- **Triangle Counting** intersects sorted forward-neighbor lists. Compare ordinary merging with a variant that uses binary search for highly unequal list lengths. Both MPI modes request remote rows in batches and reduce local 64-bit counts.

## Windows PageRank build and demo

Use Windows x64 and Visual Studio with the Desktop development with C++ workload, MSVC v145 and a Windows SDK. Open `PDC_Project/PDC_Project.vcxproj`, select **Release | x64**, and build. From a Visual Studio Developer PowerShell at this folder, the equivalent steps are:

```powershell
msbuild PDC_Project/PDC_Project.vcxproj /p:Configuration=Release /p:Platform=x64
$app = 'PDC_Project/x64/Release/PDC_Project.exe'
& $app
& $app data/dangling.txt
& $app --bench data/isolated.txt 4
```

The built-in directed cycle gives three equal scores of 1/3. The two-vertex dangling case gives scores of about 0.350877 and 0.649123. The last command checks the sequential and four parallel schedules and emits 80 measured rows. A failed input, convergence or correctness check exits nonzero.

The graph format starts with `vertex_count edge_count`, then has one directed `source destination` pair per input edge. Vertex IDs are zero-based. The loader removes duplicate edges and keeps self-loops and isolated vertices. PageRank uses damping 0.85, recycles dangling rank uniformly, and stops when the L1 update is below 1e-10 or fails at 1,000 iterations.

## Reproduce the original Windows PageRank experiment

The archived Windows timings were collected separately from the Linux cluster experiment. Use the same Release build for all modes. From the repository root:

```powershell
python scripts/generate.py
& scripts/benchmark.ps1 -Executable $app -ThreadCounts 1,2,4,8
python scripts/summarize.py
```

The generator uses only Python's standard library and creates six graphs. Scale thread counts to the physical core count on your machine. The summary script expects the full 1, 2, 4, 8-thread matrix for reproducing the reported results. The checked-in CSVs contain that matrix and one separate 8-thread diagnostic. Keep the checked-in results before running a fresh benchmark if you want to compare machines.

`--bench` loads the graph once, runs one warm-up and 16 measured trials for each mode, rotates the order and verifies each returned result outside the timed interval. `total_ms` includes solver allocation and partition setup. `iteration_ms` isolates the iteration region. `--diagnose <graph> <threads>` counts processed incoming edges and times each thread's update work separately from the benchmark. It excludes explicit barrier waiting but can include dynamic scheduling and operating system preemption.

## Attribution

The GAP Benchmark Suite (Beamer, Asanović and Patterson, 2017) provides the official v1.0 baseline and the source for the direct OpenMP patches under `experiments/gap_v1/`. GAP's legacy `pr_spmv.cc` informed the separately written Noxans PageRank implementation. The independent push verifier applies our normalized dangling rule. VEBO is related work on balancing vertices and edges. OpenAI Codex assisted with proposal drafting, implementation, validation and preparing the report and slides.

- [GAP paper](https://arxiv.org/abs/1508.03619)
- [GAP repository](https://github.com/sbeamer/gapbs)
- [VEBO](https://arxiv.org/abs/1806.06576)

The Linux experiment uses generated, scaled-down versions of GAP's Kron and Urand graph families. Connected Components uses synchronous label propagation and Triangle Counting uses ordered adjacency intersections. Both follow GAP's graph and output definitions.
