"""Verify and benchmark the three kernels in the running Noxans Compose cluster."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median, quantiles
import subprocess

COMPOSE = ["docker", "compose", "-f", "cluster/compose.yaml", "exec", "-T", "-u", "mpi", "node1"]
APP = "/opt/noxans/graphbench"
MPI = "/opt/noxans/run-mpi"
KERNELS = ("pr", "cc", "tc")


HYBRID = {"pr": "mpi-fused-hybrid", "cc": "mpi-sparse-hybrid", "tc": "mpi-adaptive-hybrid"}


def run(kernel, graph, backend, workers, trials, threads=None, app=APP):
    launch = [MPI, str(workers)] if backend.startswith("mpi") else []
    # Hybrid runs set the per-rank OpenMP team size through the environment.
    if threads is not None:
        launch += ["env", f"OMP_NUM_THREADS={threads}", "OMP_DYNAMIC=FALSE", "OMP_PROC_BIND=false"]
    command = COMPOSE + launch + [app, kernel, f"/data/{graph}.txt", backend, str(workers), str(trials)]
    output = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE, timeout=180)
    rows = list(csv.DictReader(io.StringIO(output.stdout)))
    if len(rows) != trials or [int(row["trial"]) for row in rows] != list(range(1, trials + 1)):
        raise RuntimeError(f"Unexpected trial output for {kernel} {graph} {backend} {workers}")
    return [{"graph": graph, **row} for row in rows]


def validate(app=APP):
    for workers in (1, 2, 4):
        subprocess.run(COMPOSE + [MPI, str(workers)], check=True, timeout=60)
    fixtures = (("pr", "cycle", None), ("pr", "dangling", None), ("pr", "isolated", None),
                ("cc", "triangles", 3), ("cc", "cycle", 1),
                ("tc", "triangles", 2), ("tc", "isolated", 0), ("tc", "triangle_skew", 1))
    for kernel, graph, expected in fixtures:
        cases = [("serial", 1), ("omp", 4), ("mpi", 1), ("mpi", 2), ("mpi", 4)]
        if kernel == "pr":
            cases.extend([("omp-balanced", 4), ("omp-dynamic16384", 4),
                          ("omp-dynamic256", 4), ("mpi-balanced", 4)])
        elif kernel == "cc":
            cases.extend(("mpi-sparse", workers) for workers in (1, 2, 4))
        else:
            cases.append(("omp-adaptive", 4))
            cases.extend(("mpi-adaptive", workers) for workers in (1, 2, 4))
        cases = [(backend, workers, None) for backend, workers in cases]
        # Hybrid MPI+OpenMP backends at 1, 2 and 4 ranks with 1 and 2 threads each.
        cases.extend((HYBRID[kernel], workers, threads)
                     for workers in (1, 2, 4) for threads in (1, 2))
        for backend, workers, threads in cases:
            row, = run(kernel, graph, backend, workers, 1, threads, app)
            if expected is not None and int(row["result_count"]) != expected:
                raise RuntimeError(f"Wrong result for {kernel} {graph} {backend} {workers}x{threads}")
        print(f"PASS {kernel} {graph} ({len(cases)} backend configurations)", flush=True)


def cases(kernel):
    yield "serial", 1
    for workers in (1, 2, 4):
        yield "omp", workers
        yield "mpi", workers
        if kernel == "pr":
            yield "omp-dynamic16384", workers
            yield "omp-dynamic256", workers
            yield "omp-balanced", workers
            yield "mpi-balanced", workers
        elif kernel == "cc":
            yield "mpi-sparse", workers
        else:
            yield "omp-adaptive", workers
            yield "mpi-adaptive", workers


def save_matrix(results, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "cluster_trials.csv").open("w", encoding="ascii", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    grouped = {}
    for row in results:
        key = tuple(row[field] for field in ("kernel", "graph", "backend", "workers"))
        grouped.setdefault(key, []).append(row)

    def median_ms(rows):
        return median(float(row["total_ms"]) for row in rows)

    fields = ("kernel", "graph", "backend", "workers", "median_ms", "iqr_ms", "speedup",
              "efficiency", "result_count", "iterations", "estimated_rank_work_max_over_mean",
              "label_payload_ints")
    with (directory / "cluster_summary.csv").open("w", encoding="ascii", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        for (kernel, graph, backend, workers), rows in grouped.items():
            elapsed = median_ms(rows)
            quartiles = quantiles([float(row["total_ms"]) for row in rows], method="inclusive")
            speedup = median_ms(grouped[(kernel, graph, "serial", "1")]) / elapsed
            writer.writerow((kernel, graph, backend, workers, f"{elapsed:.6f}",
                             f"{quartiles[2] - quartiles[0]:.6f}", f"{speedup:.6f}",
                             f"{speedup / int(workers):.6f}", rows[0]["result_count"],
                             rows[0]["iterations"], rows[0]["estimated_rank_work_max_over_mean"],
                             rows[0]["label_payload_ints"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--app", default=APP, help="graphbench path inside the cluster (fixture checks)")
    args = parser.parse_args()
    validate(args.app)
    if args.verify_only:
        return
    results = []
    for vertices in (4096, 16384):
        for family in ("kron", "urand"):
            graph = f"{family}_{vertices}"
            for kernel in KERNELS:
                for backend, workers in cases(kernel):
                    results.extend(run(kernel, graph, backend, workers, 16))
                print(f"Benchmarked {kernel} {graph}", flush=True)
    save_matrix(results, args.results)


if __name__ == "__main__":
    main()
