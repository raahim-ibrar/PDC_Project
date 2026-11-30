# Review of `syllabus-tuning` (Ibrahim)

Raahim, this branch starts from `syllabus-tuning` at `28adc1c`. It checks the code, inputs and results independently and adds a few report clarifications. No measured result, code path or CSV was changed. Merge whatever you agree with and drop the rest.

## What was checked

| Check | Result |
| --- | --- |
| Build the branch with CMake, GCC 13.3, `-Wall -Wextra` | Clean, no warnings |
| Every fixture through all 34 kernel and backend pairs in `graphbench` (25 backend names), with MPI at 1, 2 and 4 ranks and the hybrid modes at 2 threads per rank | All counts and residuals correct |
| Apply `experiments/gap_v1/kernels.patch` to a fresh GAP clone at `e767504` | Applies cleanly, and stock, patched and `pr_equal` build |
| GAP's own verifier on `-g 14`, `-u 14`, `-g 16` and `-u 16` for `pr`, `cc` and `tc`, stock and patched, at 1, 2 and 8 threads | 72 of 72 passed |
| Components race stress with 8 threads and 40 verified trials per graph and build | 240 of 240 passed, which is evidence but not proof of race freedom |
| Tiny fixtures with 8 threads, more threads than vertices | All pass for both builds. `pr` on `triangle_skew` needs 42 iterations, so it passes only when the cap is raised from GAP's default of 20 with `-i 1000`, as the project does |
| Input graphs against GAP's converter at `941462c` | Arc counts match all four rows of `results/gap_v1/inputs.csv` exactly |
| Every cell of Tables 2, 3 and 4 and every count in the text against `results/gap_v1/summary.csv` | All match. `scripts/check_report.py` repeats this check |
| 148 configurations in `verification.csv` | All `PASS` |

Performance was not re-measured. The review environment had two cores, so its timings would not be comparable with the Ryzen 9 6900HX results.

## Gaps addressed on this branch

All are in `REPORT.md` unless noted.

1. **Input revision.** The report said only that GAP's generator made the inputs. They come from the converter at `941462c`, and GAP v1.0's own generator gives slightly different edge sets for three of the four graphs. The inputs paragraph now names the revision, as `GAP_V1.md` already did.
2. **Headline results missing from Table 2.** The abstract's PageRank and Components results use 2 threads, but Table 2 lists only 4 and 8 threads. The caption now points to where they appear.
3. **Trial variation.** Many "lower median" cases are within run-to-run noise. Counting only differences larger than the larger IQR leaves 4 of 16 for PageRank, 1 of 16 for Components and 5 of 16 for Triangles. All three abstract results clear that margin. The PageRank low point of 0.64× has a 1.955 ms IQR on a 6.260 ms median. A short paragraph now states this.
4. **Cause of the PageRank regressions.** The equal-vertex control is slower than stock GAP in 11 of 16 cases, and the patch is slower on all four graphs at 8 threads. This points to the fixed contiguous ranges replacing `dynamic, 64`, not to the edge weighting. The control data already showed this, and the text now says it.
5. **Algorithms in Table 3.** The MPI Components solver uses label propagation while GAP uses Shiloach–Vishkin, so that column compares different algorithms as well as different timer boundaries. One sentence was added.
6. **MPI memory scaling.** Rank 0 reads and prepares the whole graph, and every rank keeps vertex-length arrays for PageRank contributions and component labels. This limits graph size to one machine's memory and is now in Limitations.
7. **New `scripts/check_report.py`.** This standard-library script checks the report's tables and quoted counts against the summary CSV and exits nonzero on a mismatch. Run `python3 scripts/check_report.py` after any report edit.

## Left for you to decide

- **Branch to submit.** `main` still holds the first experiment. Merge the final branch into `main` before submission. The report links point to `blob/syllabus-tuning/...`, so they break if that branch is deleted. Relative links would survive a merge.
- **README.** The top of `README.md` still describes the first experiment in detail. It may be worth leading with the GAP v1.0 study, since `TEAM_CONTEXT.md` and the report now do.
- **Components race.** The patch keeps GAP's unsynchronized hooking writes, and the report states this. A compare-and-swap on `comp[comp_v]`, using `platform_atomics.h`, would remove the race, but it would also change the timing being compared.
- **Hybrid thread count.** The hybrid modes fix `num_threads(2)` in `distributed.hpp` and refuse to run with fewer threads. That matches the 2 ranks × 2 threads experiment but is not configurable.
- **Course rubric.** This review did not see the instructor's requirements, so it checks consistency and correctness, not coverage of the rubric.
