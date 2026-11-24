# Noxans OpenMP PageRank

This is a CS-3006 final project based on the GAP Benchmark Suite, Paper 5. It compares destination scheduling for synchronous, normalized PageRank on one Windows machine. Keep changes small and tied to correctness, reproducibility, or the scheduling experiment.

## Build and run

- Open `PDC_Project.slnx` in Visual Studio. Use **Release | x64**, MSVC v145, C++20, and the project's existing `/openmp` setting.
- From a Visual Studio Developer PowerShell at the repository root, build with `msbuild PDC_Project/PDC_Project.vcxproj /p:Configuration=Release /p:Platform=x64`. The project-only build writes `PDC_Project/x64/Release/PDC_Project.exe`.
- Run the executable without arguments for the three-vertex cycle. Pass a path such as `data/dangling.txt` to run the sequential solver on that graph. The expected ranks for the dangling pair are about 0.350877 and 0.649123.
- Run `PDC_Project/x64/Release/PDC_Project.exe --bench data/isolated.txt 4` to exercise all schedules. For solver changes, run the cycle, dangling, and isolated graph fixtures at one and multiple threads.

## Preserve these experiment controls

- The implementation is in `PDC_Project/main.cpp`. Graphs use zero-based directed edges and CSR for incoming neighbors. The loader removes duplicate edges and preserves isolated vertices and self-loops.
- Keep the sequential solver and the OpenMP variants on the same update rule, with damping 0.85, uniform redistribution of dangling mass, an L1 stopping threshold of 1e-10, and a 1,000-iteration cap. Complete updates before swapping buffers. Verify ranks with the independent serial push pass.
- Compare static, dynamic chunks of 16,384, dynamic chunks of 256, and balanced contiguous ranges. Build the balanced ranges once per solve from cumulative work `v + CSR_offset[v]` using the actual team size. Keep the fine dynamic baseline and avoid claiming that balanced ranges are universally faster.
- With Python and PowerShell, run `python scripts/generate.py`, then `& scripts/benchmark.ps1 -Executable PDC_Project/x64/Release/PDC_Project.exe -ThreadCounts 1,2,4,8` on a machine with at least eight physical cores. Use fewer threads on smaller machines. `python scripts/summarize.py` summarizes the full four-count matrix.
- Include setup in full-trial time. Keep verification and printing outside the timer. Run thread diagnostics separately. Preserve the checked-in measurements when running new experiments, for example by running in a separate checkout. Report the machine and build settings for any new timings.

## Repository hygiene

Commit source, project files, small fixtures, scripts, docs, and intentional result snapshots. Leave Visual Studio user settings, build products, generated large graphs, and submission archives out of Git. See the README for sources and assistance disclosure.
