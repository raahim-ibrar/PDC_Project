# Edge-balanced scheduling for GAP Connected Components

This experiment directly adapts the Shiloach–Vishkin `cc_sv` kernel from the [official GAP reference at commit 941462c](https://github.com/sbeamer/gapbs/blob/941462c7c42e786e4e006a9211b0576ef78d23f7/src/cc_sv.cc). The [original cross-implementation comparison](GAP_COMPARISON.md) measures Noxans's label-propagation solver separately.

## Change

GAP's baseline hands out 16,384 vertices at a time in the hooking loop. The [edge-balanced patch](experiments/gap_cc/edge_balanced.patch) estimates the first `v` rows' work as `v + CSR_offset[v]`, then binary-searches this prefix to give the actual OpenMP team contiguous ranges with approximately equal work. It builds the ranges once per timed trial and reuses them in each hooking round. The hooking rule, path compression, graph representation, and verifier are shared with upstream.

The patch retains GAP's concurrent parent updates for a scheduling-only comparison. Those unsynchronized accesses are inherited from upstream. The measured checks establish the resulting partitions on the tested inputs and do not establish race freedom on arbitrary graphs.

## Method

The two executables ran in the same Ubuntu container on one Ryzen 9 6900HX, built with GCC and the same `-O3 -march=native -fopenmp` flags. The four Kron and Urand inputs are checksum-verified copies of the edge lists from our official GAP comparison. Each input used 1, 2, 4, and 8 threads. Each configuration used two blocks of eight measured trials with a discarded warm-up per block. The original executable ran first in block one and the patched executable ran first in block two.

The built-in GAP timer excludes graph loading and verification. The patched variant's partition setup is inside the timer. GAP runs its independent connected-components verifier on every trial, including warm-ups, and the harness checks the reported component count against the previous validated comparison. A directed fixture also checks the result when there are fewer vertices than threads.

## Direct comparison with the shipped schedule

Median milliseconds, with the ratio calculated from unrounded medians.

| Graph | GAP at 4 threads | Edge-balanced at 4 threads | GAP at 8 threads | Edge-balanced at 8 threads | 8-thread speedup |
|---|---:|---:|---:|---:|---:|
| Kron, scale 14 | 2.110 | 0.820 | 2.525 | 0.590 | 4.28x |
| Urand, scale 14 | 1.430 | 0.760 | 2.315 | 0.430 | 5.38x |
| Kron, scale 16 | 3.375 | 3.820 | 4.890 | 2.080 | 2.35x |
| Urand, scale 16 | 2.260 | 1.995 | 2.765 | 1.690 | 1.64x |

Edge balancing lowered the eight-thread medians in both blocks on all four inputs. At four threads, the larger Kron comparison changed direction between blocks, with a slower pooled median for the patch. The official schedule has only one hooking chunk on each of the smaller graphs and only three and four chunks on the larger Kron and Urand inputs, respectively. More threads can participate in hooking with the contiguous per-thread ranges. Hooking rounds can also change with execution order, so the measured gains reflect the effect of scheduling on the complete solve.

[Inputs](results/gap_cc_schedule/inputs.csv) · [32 configurations](results/gap_cc_schedule/summary.csv) · [512 verified timed trials](results/gap_cc_schedule/trials.csv)

## Equal-vertex scheduling control

The follow-up rebuilt the same GAP source with plain `schedule(static)` in the hooking loop. That control gives approximately equal numbers of vertices per thread without computing edge weights. All three executables repeated the same four- and eight-thread cases. Each row below uses medians from this follow-up only.

| Graph | Threads | Shipped GAP, ms | Equal vertices, ms | Edge-balanced, ms |
|---|---:|---:|---:|---:|
| Kron, scale 14 | 4 | 2.125 | 1.200 | 0.825 |
| Kron, scale 14 | 8 | 2.520 | 0.630 | 0.660 |
| Urand, scale 14 | 4 | 1.415 | 0.580 | 0.655 |
| Urand, scale 14 | 8 | 1.515 | 0.520 | 0.450 |
| Kron, scale 16 | 4 | 4.795 | 2.885 | 2.505 |
| Kron, scale 16 | 8 | 5.170 | 2.440 | 2.020 |
| Urand, scale 16 | 4 | 2.200 | 2.480 | 2.065 |
| Urand, scale 16 | 8 | 2.640 | 2.240 | 1.900 |

Plain static scheduling recovered much of the gain over the shipped kernel. Edge balancing lowered the pooled median relative to static in six of eight cases and won both trial blocks in five cases. Its clearest larger-Kron result came at eight threads. There the full change moved the median from 5.170 to 2.020 ms, and edge weighting improved on the equal-vertex control's 2.440 ms by 17%. The larger four-thread Kron result was sensitive to the run and block.

All 896 measured trials across the two experiments passed verification. [Control summary](results/gap_cc_schedule/static_control/summary.csv) · [384 verified control trials](results/gap_cc_schedule/static_control/trials.csv)

## Reproduction

Use the same Linux directory and prerequisites as the [official GAP comparison](GAP_COMPARISON.md). It must contain the pinned `gap-reference/gapbs` checkout, the four generated `.el` files in `data/`, the directed fixture `data/triangles.txt`, and the previous baseline manifests in `results/gap_reference/`.

Copy `experiments/gap_cc/edge_balanced.patch` to `gap-reference/edge_balanced.patch` and copy `scripts/run_gap_cc_schedule.sh` and `scripts/benchmark_gap_cc.py` to `gap-reference/scripts/` alongside the existing comparison scripts. From the workspace root, run:

```sh
sh gap-reference/scripts/run_gap_cc_schedule.sh
sh gap-reference/scripts/run_gap_cc_schedule.sh --static-control
```

The runner compiles the baseline from the pinned archive, applies the patch for the second executable, writes results to `results/gap_cc_schedule/`, and stops the container on exit. The second command includes plain OpenMP static scheduling as a third executable and writes its own results under `static_control/`. The [GAP license](experiments/gap_cc/LICENSE-GAP) accompanies the patch.
