"""Verify and time the hybrid MPI+OpenMP backends against stock GAP v1.0 and pure MPI."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median, quantiles

from benchmark_cluster import HYBRID, validate
from benchmark_gap_v1 import COUNTS, MPI, MPI_BACKENDS, TOLERANCE, load_inputs, record_mpi_trials, run_node
from tune_cluster import write_csv

# (ranks, OpenMP threads per rank). Total workers are 2, 4, 8 and 8.
CONFIGS = ((1, 2), (2, 2), (4, 2), (2, 4))
REPO = Path(__file__).resolve().parent.parent


def hybrid_run(app, kernel, graph, ranks, threads, trials):
    """Run one verified graphbench launch. graphbench also verifies a warm-up trial."""
    backend = HYBRID[kernel]
    cmd = [MPI, str(ranks), "env", f"OMP_NUM_THREADS={threads}", "OMP_DYNAMIC=FALSE",
           "OMP_PROC_BIND=false", app, kernel, f"/data/{graph['graph']}.txt", backend,
           str(ranks), str(trials)]
    if kernel == "pr":
        cmd.append(TOLERANCE)
    rows = list(csv.DictReader(io.StringIO(run_node(cmd))))
    if len(rows) != trials:
        raise ValueError(f"Expected {trials} verified trials for {backend} {graph['graph']}")
    for trial, row in enumerate(rows, 1):
        if (row["backend"] != backend or int(row["workers"]) != ranks or int(row["trial"]) != trial
                or int(row["vertices"]) != graph["vertices"]
                or int(row["input_csr_edges"]) != graph["arcs"]
                or (kernel == "pr" and not 0 <= float(row["residual"]) < float(TOLERANCE))
                or (kernel in COUNTS and int(row["result_count"]) != graph[kernel])):
            raise ValueError(f"Unexpected hybrid result for {backend} {graph['graph']}: {row}")
    return rows


def archived(path, mode_filter):
    with (REPO / path).open(newline="", encoding="ascii") as source:
        return {(r["graph"], r["kernel"], int(r["workers"])): r
                for r in csv.DictReader(source) if mode_filter(r["mode"])}


def summarize(trials):
    stock = archived("results/gap_v1/summary.csv", lambda mode: mode == "stock")
    pure = archived("results/gap_v1_mpi_phases/summary.csv", lambda mode: mode.startswith("mpi-"))
    groups = {}
    for row in trials:
        groups.setdefault((row["graph"], row["kernel"], row["mode"], row["ranks"], row["threads"]),
                          []).append(row)
    for (graph, kernel, mode, ranks, threads), group in groups.items():
        result = {"graph": graph, "kernel": kernel, "mode": mode, "ranks": ranks,
                  "threads": threads, "workers": ranks * threads}
        for phase in ("total", "setup", "solve"):
            times = [float(row[f"{phase}_ms"]) for row in group]
            q1, center, q3 = quantiles(times, method="inclusive")
            result[f"{phase}_median_ms"] = f"{center:.6f}"
            result[f"{phase}_iqr_ms"] = f"{q3 - q1:.6f}"
            blocks = [median(float(r[f"{phase}_ms"]) for r in group if r["block"] == b) for b in (1, 2)]
            result[f"{phase}_block1_median_ms"] = f"{blocks[0]:.6f}"
            result[f"{phase}_block2_median_ms"] = f"{blocks[1]:.6f}"
        solve = float(result["solve_median_ms"])
        total = float(result["total_median_ms"])
        # Stock GAP at the same total worker count, as in the MPI phase study.
        gap = float(stock[graph, kernel, ranks * threads]["median_ms"])
        # Pure MPI (one thread per rank) at the same rank count.
        mpi = pure[graph, kernel, ranks]
        result.update({
            "gap_workers": ranks * threads, "gap_median_ms": f"{gap:.6f}",
            "gap_over_hybrid_solve": f"{gap / solve:.6f}",
            "gap_over_hybrid_total": f"{gap / total:.6f}",
            "pure_mpi_mode": mpi["mode"], "pure_mpi_solve_ms": mpi["solve_median_ms"],
            "pure_mpi_over_hybrid_solve": f"{float(mpi['solve_median_ms']) / solve:.6f}",
            "iterations": group[0]["iterations"],
        })
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", help="Staged graphbench path inside the cluster")
    parser.add_argument("--results", type=Path, default=Path("results/gap_v1_hybrid"))
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--stability-runs", type=int, default=5,
                        help="Repeated 4x2 CC hybrid launches per graph (each verifies 21 solves)")
    args = parser.parse_args()
    for existing in ("gap_v1", "gap_v1_mpi_phases"):
        if args.results.resolve() == (REPO / "results" / existing).resolve():
            parser.error("Write hybrid results to a separate directory")

    # Fixtures: every backend, plus the hybrids at 1/2/4 ranks x 1/2 threads.
    validate(args.app)
    graphs = load_inputs()
    verification = []
    for graph in graphs:
        for kernel in MPI_BACKENDS:
            for ranks, threads in CONFIGS:
                row, = hybrid_run(args.app, kernel, graph, ranks, threads, 1)
                verification.append({"graph": graph["graph"], "kernel": kernel, "mode": HYBRID[kernel],
                                     "ranks": ranks, "threads": threads,
                                     "result_count": row["result_count"] if kernel in COUNTS else "",
                                     "residual": row["residual"] if kernel == "pr" else "",
                                     "iterations": row["iterations"], "verified": "PASS"})
        print(f"Verified {graph['graph']} hybrids at {CONFIGS}.", flush=True)
    # Components stability: repeated 4 ranks x 2 threads launches, every solve verified.
    stability = []
    for graph in graphs:
        rounds = set()
        for run in range(1, args.stability_runs + 1):
            rows = hybrid_run(args.app, "cc", graph, 4, 2, 20)
            rounds.update(row["iterations"] for row in rows)
        stability.append({"graph": graph["graph"], "launches": args.stability_runs,
                          "verified_solves": args.stability_runs * 21,
                          "iterations_seen": " ".join(sorted(rounds, key=int)), "verified": "PASS"})
        print(f"CC hybrid 4x2 stable on {graph['graph']}: rounds {sorted(rounds, key=int)}", flush=True)
    if args.verify_only:
        return

    trials = []
    for graph in graphs:
        for kernel in MPI_BACKENDS:
            for block, order in enumerate((CONFIGS, CONFIGS[::-1]), 1):
                for ranks, threads in order:
                    rows = hybrid_run(args.app, kernel, graph, ranks, threads, 8)
                    start = len(trials)
                    record_mpi_trials(trials, graph, kernel, HYBRID[kernel], ranks, block, rows)
                    for row in trials[start:]:
                        row.update({"ranks": ranks, "threads": threads, "workers": ranks * threads})
            print(f"Timed {graph['graph']} {kernel}.", flush=True)
    args.results.mkdir(parents=True, exist_ok=True)
    write_csv(args.results / "inputs.csv", graphs)
    write_csv(args.results / "verification.csv", verification)
    write_csv(args.results / "cc_stability.csv", stability)
    write_csv(args.results / "trials.csv", trials)
    write_csv(args.results / "summary.csv", list(summarize(trials)))


if __name__ == "__main__":
    main()
