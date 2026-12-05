"""Summarize the PMPI profile of our MPI and hybrid backends (run from the repository root).

Reads results/gap_v1_mpi_profile/raw/ (scripts/profile_mpi_hybrid.sh) and the model in
results/gap_v1_model/volume.csv (scripts/model_comm_volume.py), and writes:
  results/gap_v1_mpi_profile/collectives.csv  MPI time and bytes per trial by phase and call
  results/gap_v1_mpi_profile/summary.csv      solve time, MPI share of solve, measured vs model bytes
  results/gap_v1_model/amdahl.csv             Amdahl bound from the 1-rank setup share vs measured
The profiler puts graphbench's verified warm-up trial (and MPI's first-contact TCP connections)
in a separate "warmup" phase, so per-trial values divide by the printed trials and cover exactly
the trials whose solve times graphbench prints. MPI time per rank includes time spent waiting
inside collectives for slower ranks.
"""

import csv
import re
from collections import defaultdict
from pathlib import Path

RESULTS = Path("results")
RAW = RESULTS / "gap_v1_mpi_profile"
OUT = RESULTS / "gap_v1_mpi_profile"
MODEL = RESULTS / "gap_v1_model"
GRAPHS = ("gap_kron_16384", "gap_urand_16384", "gap_kron_65536", "gap_urand_65536")
CONFIGS = ("2x1", "4x1", "2x2", "4x2")


def read(path):
    with path.open(newline="", encoding="ascii") as source:
        return list(csv.DictReader(source))


def write(path, rows):
    with path.open("w", newline="", encoding="ascii") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse(path):
    lines = path.read_text().splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("kernel,backend,"))
    trials = [row for row in csv.DictReader(l for l in lines[header:] if not l.startswith("mpiprof,"))
              if row.get("trial", "").isdigit()]
    prof = defaultdict(lambda: [0.0, 0.0, 0.0])  # (rank, phase, call) -> count, ms, bytes
    for line in lines:
        if line.startswith("mpiprof,"):
            _, rank, phase, call, count, ms, nbytes = line.split(",")
            prof[int(rank), phase, call] = [float(count), float(ms), float(nbytes)]
    return trials, prof


def main():
    model = {(r["graph"], int(r["ranks"])): r for r in read(MODEL / "volume.csv")}
    collectives, summary = [], []
    for graph in GRAPHS:
        for kernel in ("pr", "cc", "tc"):
            for config in CONFIGS:
                ranks, threads = map(int, config.split("x"))
                trials, prof = parse(RAW / "raw" / f"{kernel}_{graph}_{config}.txt")
                assert [r["trial"] for r in trials] == [str(t) for t in range(1, len(trials) + 1)]
                launches = len(trials)
                per = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])  # (phase, call) -> count, mean ms, max ms, bytes
                for (rank, phase, call), (count, ms, nbytes) in prof.items():
                    # PageRank and Components make no MPI_Reduce in the solve, so the first
                    # Reduce after it is graphbench's phase-timer reduction, which happens after
                    # the solve clock stops. (Triangles' first Reduce is its count, in the solve.)
                    if phase == "solve" and call == "Reduce" and kernel != "tc":
                        phase = "other"
                    entry = per[phase, call]
                    entry[0] += count / ranks / launches
                    entry[1] += ms / ranks / launches
                    entry[2] = max(entry[2], ms / launches)
                    entry[3] += nbytes / launches
                for (phase, call), (count, mean_ms, max_ms, nbytes) in sorted(per.items()):
                    collectives.append({"graph": graph, "kernel": kernel, "config": config,
                                        "phase": phase, "call": call, "calls_per_trial": f"{count:.1f}",
                                        "mean_rank_ms_per_trial": f"{mean_ms:.4f}",
                                        "max_rank_ms_per_trial": f"{max_ms:.4f}",
                                        "bytes_per_trial": f"{nbytes:.0f}"})
                solve_ms = sum(float(r["solve_ms"]) for r in trials) / len(trials)
                setup_ms = sum(float(r["setup_ms"]) for r in trials) / len(trials)
                # Ranks other than 0 wait in the boundary broadcast while rank 0 converts the graph.
                waits = [prof[r, "setup", "Bcast"][1] / launches for r in range(1, ranks)]
                mpi_solve = sum(v[1] for (p, c), v in per.items() if p == "solve")
                iterations = int(trials[0]["iterations"])
                m = model[graph, ranks]
                if kernel == "pr":
                    measured = per["solve", "Allgatherv"][3]
                    predicted = iterations * int(m["pr_bytes_per_iteration"])
                elif kernel == "cc":
                    measured = per["solve", "Alltoallv"][3]
                    predicted = int(m["cc_subscribe_bytes"]) + int(m["cc_update_bytes_total"])
                else:
                    measured = per["solve", "Alltoallv"][3]
                    predicted = int(m["tc_request_bytes"]) + int(m["tc_reply_bytes"])
                top = max(((c, v[1]) for (p, c), v in per.items() if p == "solve"), key=lambda x: x[1])
                summary.append({"graph": graph, "kernel": kernel, "config": config,
                                "trials": len(trials), "iterations": iterations,
                                "setup_mean_ms": f"{setup_ms:.3f}",
                                "bcast_wait_share_of_setup": f"{sum(waits) / len(waits) / setup_ms:.4f}",
                                "solve_mean_ms": f"{solve_ms:.3f}",
                                "mpi_solve_ms_mean_rank": f"{mpi_solve:.3f}",
                                "mpi_share_of_solve": f"{mpi_solve / solve_ms:.4f}",
                                "top_solve_call": top[0], "top_solve_call_ms": f"{top[1]:.3f}",
                                "measured_payload_bytes": f"{measured:.0f}",
                                "model_payload_bytes": predicted,
                                "model_error": f"{measured / predicted - 1:.4f}",
                                # graphbench's own count of label-update ints (Components only).
                                "graphbench_label_payload_ints":
                                    trials[0]["label_payload_ints"] if kernel == "cc" else "",
                                "model_label_payload_ints": m["cc_label_payload_ints"] if kernel == "cc" else ""})
    write(OUT / "collectives.csv", collectives)
    write(OUT / "summary.csv", summary)

    # Amdahl: rank 0's graph conversion and distribution is serial, so the 1-rank setup
    # share f bounds the speedup of the whole trial at p workers: S <= 1 / (f + (1 - f) / p).
    phases = {(r["graph"], r["kernel"], int(r["workers"])): r
              for r in read(RESULTS / "gap_v1_mpi_phases/summary.csv")}
    hybrid = {(r["graph"], r["kernel"], int(r["ranks"]), int(r["threads"])): r
              for r in read(RESULTS / "gap_v1_hybrid/summary.csv")}
    amdahl = []
    for graph in GRAPHS:
        for kernel in ("pr", "cc", "tc"):
            one = phases[graph, kernel, 1]
            total1 = float(one["median_ms"])
            f = float(one["setup_median_ms"]) / total1
            points = [(r, 1, float(phases[graph, kernel, r]["median_ms"])) for r in (2, 4)]
            points += [(r, t, float(hybrid[graph, kernel, r, t]["total_median_ms"]))
                       for r, t in ((1, 2), (2, 2), (4, 2), (2, 4))]
            for r, t, total in points:
                p = r * t
                amdahl.append({"graph": graph, "kernel": kernel, "ranks": r, "threads": t, "workers": p,
                               "serial_fraction_f": f"{f:.3f}",
                               "amdahl_bound": f"{1 / (f + (1 - f) / p):.2f}",
                               "measured_speedup": f"{total1 / total:.2f}"})
    write(MODEL / "amdahl.csv", amdahl)
    for name in (OUT / "summary.csv", MODEL / "amdahl.csv"):
        print(f"== {name}\n" + name.read_text())


if __name__ == "__main__":
    main()
