"""Compare syllabus-based candidates without replacing the existing benchmark results."""

import argparse
import csv
from pathlib import Path
from random import Random
from statistics import median, quantiles

import benchmark_cluster as cluster

BACKENDS = {
    "pr": ("serial", "omp", "omp-dynamic256", "omp-balanced", "omp-guided", "omp-simd",
           "mpi", "mpi-balanced", "mpi-fused", "mpi-fused-balanced"),
    "cc": ("serial", "omp", "omp-csr", "mpi", "mpi-sparse", "mpi-csr"),
    "tc": ("serial", "omp", "omp-adaptive", "omp-csr", "omp-degree",
           "mpi", "mpi-adaptive", "mpi-csr", "mpi-degree"),
}
NEW = {
    "pr": ("omp-guided", "omp-simd", "mpi-fused", "mpi-fused-balanced"),
    "cc": ("omp-csr", "mpi-csr"),
    "tc": ("omp-csr", "mpi-csr", "omp-degree", "mpi-degree"),
}
FOLLOW_UP = {
    "pr": ("serial", "omp", "omp-dynamic256", "omp-dynamic1024", "omp-guided", "omp-simd",
           "mpi-fused", "mpi-fused-hybrid"),
    "cc": ("serial", "serial-csr", "omp-csr", "omp-csr-jump", "mpi-csr", "mpi-csr-jump"),
    "tc": ("serial", "serial-csr", "serial-degree", "omp-csr", "omp-degree",
           "mpi-degree", "mpi-degree-hybrid"),
}
FOLLOW_UP_NEW = {
    "pr": ("mpi-fused-hybrid", "omp-dynamic1024"),
    "cc": ("serial-csr", "omp-csr-jump", "mpi-csr-jump"),
    "tc": ("serial-csr", "serial-degree", "mpi-degree-hybrid"),
}
FIXTURES = {
    "pr": (("cycle", 0), ("dangling", 0), ("isolated", 0)),
    "cc": (("cycle", 1), ("triangles", 3), ("triangle_skew", 2)),
    "tc": (("cycle", 1), ("isolated", 0), ("triangles", 2), ("triangle_skew", 1)),
}


def verify(backends_by_kernel):
    for kernel, backends in backends_by_kernel.items():
        for backend in backends:
            for graph, expected in FIXTURES[kernel]:
                workers = 1 if backend.startswith("serial") else (4 if graph != "cycle" else 2)
                row, = cluster.run(kernel, graph, backend, workers, 1)
                if int(row["result_count"]) != expected:
                    raise ValueError(f"{kernel} {graph} {backend}: expected {expected}")
            print("PASS", kernel, backend, flush=True)


def write_csv(path, rows):
    with path.open("w", encoding="ascii", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(graphs, requested, directory, trials, follow_up):
    directory.mkdir(parents=True, exist_ok=True)
    raw = []
    summaries = []
    for graph in graphs:
        modes = FOLLOW_UP if follow_up else BACKENDS
        if graph == "path_2048":
            modes = {"cc": modes["cc"]}
        for kernel, backends in modes.items():
            order = list(backends)
            Random(f"{graph}/{kernel}/{requested}").shuffle(order)
            values = {backend: [] for backend in backends}
            iterations = {}
            def workers_for(backend):
                if backend.startswith("serial"):
                    return 1
                return 4 if follow_up and backend.startswith("omp") else requested

            for block, batch in enumerate((order, order[::-1]), start=1):
                for backend in batch:
                    rows = cluster.run(kernel, graph, backend, workers_for(backend), trials)
                    raw.extend({"block": block, **row} for row in rows)
                    values[backend].extend(float(row["total_ms"]) for row in rows)
                    iterations[backend] = rows[0]["iterations"]
            serial = median(values["serial"])
            for backend in backends:
                samples = values[backend]
                q1, _, q3 = quantiles(samples, method="inclusive")
                center = median(samples)
                summaries.append({
                    "graph": graph, "kernel": kernel, "backend": backend,
                    "workers": workers_for(backend),
                    "threads_per_rank": 2 if backend.endswith("-hybrid") else 1,
                    "iterations": iterations[backend],
                    "median_ms": f"{center:.6f}", "iqr_ms": f"{q3-q1:.6f}",
                    "first_block_ms": f"{median(samples[:trials]):.6f}",
                    "second_block_ms": f"{median(samples[trials:]):.6f}",
                    "speedup": f"{serial/center:.6f}",
                })
            print(f"Completed {graph} {kernel}, {requested} workers", flush=True)
    write_csv(directory / "trials.csv", raw)
    write_csv(directory / "summary.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", default="/tmp/noxans-tuning-graphbench")
    parser.add_argument("--results", type=Path, default=Path("results/syllabus"))
    parser.add_argument("--workers", type=int, choices=(2, 4), default=4)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--graphs", nargs="+",
                        default=("kron_4096", "urand_4096", "kron_16384", "urand_16384"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--follow-up", action="store_true")
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials must be at least 2 per block")
    cluster.APP = args.app
    if args.verify:
        verify(FOLLOW_UP_NEW if args.follow_up else NEW)
    benchmark(args.graphs, args.workers, args.results, args.trials, args.follow_up)


if __name__ == "__main__":
    main()
