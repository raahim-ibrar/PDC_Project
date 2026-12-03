"""Supplementary scale-18 check: stock GAP v1.0 against the hybrid and R x 1 MPI backends.

Tests whether the hybrid's gap to stock GAP narrows on larger inputs. Stock GAP is
re-run in the same session. Usage (via run_gap_v1_scale18.sh):
    benchmark_gap_v1_scale18.py STAGE [--verify-only] [--kron-tc-trials N]
"""

import argparse
import csv
from hashlib import file_digest
from pathlib import Path
import re
from statistics import median, quantiles

import benchmark_gap_v1
from benchmark_gap_v1 import (COUNTS, MPI_BACKENDS, PASSES, RESIDUAL, gap_command, gap_run,
                              mpi_run, run_node)
from benchmark_gap_v1_hybrid import HYBRID, hybrid_run
from tune_cluster import write_csv

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results/gap_v1_scale18"
# (mode, ranks, threads). GAP rows use threads only; R x 1 uses the pure MPI backends.
CONFIGS = (("stock", 1, 4), ("stock", 1, 8), ("hybrid", 2, 2), ("hybrid", 4, 2),
           ("hybrid", 2, 4), ("mpi", 4, 1))


def load_manifest():
    with (RESULTS / "inputs.csv").open(newline="", encoding="ascii") as source:
        graphs = list(csv.DictReader(source))
    for graph in graphs:
        edge_list = Path("data") / (graph["graph"] + ".el")
        with edge_list.open("rb") as el, edge_list.with_suffix(".txt").open("rb") as txt:
            header = txt.readline()
            if (file_digest(el, "sha256").hexdigest() != graph["edge_list_sha256"]
                    or tuple(map(int, header.split())) != (int(graph["vertices"]), int(graph["arcs"]))
                    or file_digest(txt, "sha256").hexdigest() != graph["edge_list_sha256"]):
                raise ValueError(f"Scale-18 input differs from its manifest: {edge_list}")
        for field in ("scale", "vertices", "arcs", "isolates_removed"):
            graph[field] = int(graph[field])
    return graphs


def gap_reference(stage, kernel, graph, path, threads):
    """Run stock GAP once with its verifier and return its count (cc/tc) or residual (pr)."""
    output = run_node(gap_command(stage, kernel, "stock", path, threads, 1, True))
    if PASSES.findall(output) != ["PASS"]:
        raise ValueError(f"GAP verifier failed for {kernel} {path}\n{output}")
    if kernel == "pr":
        return None, float(RESIDUAL.findall(output)[-1])
    return int(re.search(COUNTS[kernel], output, re.MULTILINE)[1]), None


def run_config(stage, kernel, graph, mode, ranks, threads, trials):
    """Return rows of (total, setup, solve, iterations); GAP has no phase split."""
    path = f"/data/{graph['graph']}.el"
    if mode == "stock":
        # GAP runs one extra trial that is discarded as the warm-up.
        times, rounds, _, _ = gap_run(stage, kernel, "stock", graph, path, threads, trials + 1,
                                      verify=(kernel == "cc"))
        return [(t, "", "", r) for t, r in zip(times[1:], rounds[1:])]
    # graphbench runs and verifies its own warm-up trial before the timed ones.
    rows = (hybrid_run(f"{stage}/graphbench", kernel, graph, ranks, threads, trials)
            if mode == "hybrid" else mpi_run(stage, kernel, graph, ranks, trials))
    return [(float(r["total_ms"]), float(r["setup_ms"]), float(r["solve_ms"]), r["iterations"])
            for r in rows]


def summarize(trials):
    groups = {}
    for row in trials:
        groups.setdefault(tuple(row[k] for k in ("graph", "kernel", "mode", "ranks", "threads")),
                          []).append(row)
    for (graph, kernel, mode, ranks, threads), group in groups.items():
        result = {"graph": graph, "kernel": kernel, "mode": mode, "ranks": ranks,
                  "threads": threads, "workers": ranks * threads, "trials": len(group)}
        for phase in ("total", "setup", "solve"):
            if mode == "stock" and phase != "total":
                for suffix in ("median_ms", "iqr_ms", "block1_median_ms", "block2_median_ms"):
                    result[f"{phase}_{suffix}"] = ""
                continue
            times = [float(r[f"{phase}_ms"]) for r in group]
            q1, center, q3 = quantiles(times, method="inclusive")
            result[f"{phase}_median_ms"] = f"{center:.6f}"
            result[f"{phase}_iqr_ms"] = f"{q3 - q1:.6f}"
            for b in (1, 2):
                result[f"{phase}_block{b}_median_ms"] = \
                    f"{median(float(r[f'{phase}_ms']) for r in group if r['block'] == b):.6f}"
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", help="Stage with stock/{pr,cc,tc} and graphbench inside the cluster")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--kron-tc-trials", type=int, default=8,
                        help="Timed trials per block for Kron Triangles (reduce if a trial is slow)")
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds allowed per cluster launch")
    args = parser.parse_args()
    benchmark_gap_v1.TIMEOUT = args.timeout
    graphs = load_manifest()

    # Answers first: GAP's verifier sets the expected counts; graphbench checks its own
    # independent serial reference on rank 0, and the runner checks both agree.
    verification = []
    for graph in graphs:
        path = f"/data/{graph['graph']}.el"
        for kernel in MPI_BACKENDS:
            count, residual = gap_reference(args.stage, kernel, graph, path, 8)
            if kernel in COUNTS:
                graph[kernel] = count
            verification.append({"graph": graph["graph"], "kernel": kernel, "mode": "stock",
                                 "ranks": 1, "threads": 8, "result_count": count or "",
                                 "residual": residual if residual is not None else "",
                                 "verified": "PASS"})
            for mode, ranks, threads in (("hybrid", 4, 2), ("mpi", 4, 1)):
                rows = (hybrid_run(f"{args.stage}/graphbench", kernel, graph, ranks, threads, 1)
                        if mode == "hybrid" else mpi_run(args.stage, kernel, graph, ranks, 1))
                verification.append({"graph": graph["graph"], "kernel": kernel,
                                     "mode": HYBRID[kernel] if mode == "hybrid" else MPI_BACKENDS[kernel],
                                     "ranks": ranks, "threads": threads,
                                     "result_count": rows[0]["result_count"] if kernel in COUNTS else "",
                                     "residual": rows[0]["residual"] if kernel == "pr" else "",
                                     "verified": "PASS"})
            print(f"Verified {graph['graph']} {kernel}: GAP 8T, hybrid 4x2, MPI 4x1.", flush=True)
    write_csv(RESULTS / "inputs.csv", graphs)
    write_csv(RESULTS / "verification.csv", verification)
    if args.verify_only:
        return

    trials = []
    for graph in graphs:
        for kernel in MPI_BACKENDS:
            count = (args.kron_tc_trials if kernel == "tc" and "kron" in graph["graph"] else 8)
            for block, order in enumerate((CONFIGS, CONFIGS[::-1]), 1):
                for mode, ranks, threads in order:
                    rows = run_config(args.stage, kernel, graph, mode, ranks, threads, count)
                    for trial, (total, setup, solve, rounds) in enumerate(rows, 1):
                        trials.append({"graph": graph["graph"], "kernel": kernel,
                                       "mode": {"stock": "stock", "hybrid": HYBRID[kernel],
                                                "mpi": MPI_BACKENDS[kernel]}[mode],
                                       "ranks": ranks, "threads": threads, "workers": ranks * threads,
                                       "block": block, "trial": trial, "total_ms": total,
                                       "setup_ms": setup, "solve_ms": solve, "iterations": rounds})
            print(f"Timed {graph['graph']} {kernel} ({count} trials per block).", flush=True)
            write_csv(RESULTS / "trials.csv", trials)
    write_csv(RESULTS / "summary.csv", list(summarize(trials)))


if __name__ == "__main__":
    main()
