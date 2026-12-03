"""Compare the paper's GAP v1.0 kernels and their patches on identical inputs."""

import argparse
import csv
from hashlib import file_digest
import io
import math
from pathlib import Path
import re
from statistics import median, quantiles
import subprocess

from benchmark_cluster import COMPOSE, MPI
from benchmark_gap import GRAPH_STATS, TRIAL_TIME
from tune_cluster import write_csv


REFERENCE = Path("results/gap_reference")
THREADS = (1, 2, 4, 8)
RANKS = (1, 2, 4)
MPI_BACKENDS = {"pr": "mpi-fused", "cc": "mpi-sparse", "tc": "mpi-adaptive"}
TOLERANCE = "1e-4"
TIMEOUT = 300  # seconds per cluster launch; larger inputs may raise it
PASSES = re.compile(r"^Verification:\s+(PASS|FAIL)[ \t]*$", re.MULTILINE)
ROUNDS = re.compile(r"^\s*(\d+)\s+[0-9]+\.[0-9]+[ \t]*$", re.MULTILINE)
HOOKING = re.compile(r"^Shiloach-Vishkin took (\d+) iterations$", re.MULTILINE)
RESIDUAL = re.compile(r"^Total Error:\s+([0-9.]+)$", re.MULTILINE)
COUNTS = {"cc": r"^There are (\d+) components$", "tc": r"^(\d+) triangles$"}


def run_node(command, *, input_text=None):
    return subprocess.run(COMPOSE + command, input=input_text, text=True, check=True,
                          stdout=subprocess.PIPE, timeout=TIMEOUT).stdout


def gap_command(stage, kernel, mode, path, workers, trials, verify):
    program = ("patched/pr_equal" if mode == "equal_vertices" else
               f"{mode}/{kernel}")
    command = [
        "env", f"OMP_NUM_THREADS={workers}", "OMP_DYNAMIC=FALSE",
        "OMP_PLACES=cores", "OMP_PROC_BIND=close",
        f"{stage}/{program}", "-s", "-f", path, "-n", str(trials), "-a",
    ]
    if kernel == "pr":
        command += ["-i", "1000", "-t", TOLERANCE]
    if verify:
        command.append("-v")
    return command


def gap_run(stage, kernel, mode, graph, path, workers, trials, verify):
    output = run_node(gap_command(stage, kernel, mode, path, workers, trials, verify))
    stats = GRAPH_STATS.search(output)
    times = [1000 * float(t) for t in TRIAL_TIME.findall(output)]
    if (not stats or tuple(map(int, stats.groups())) != (graph["vertices"], graph["arcs"] // 2)
            or len(times) != trials or (verify and PASSES.findall(output) != ["PASS"] * trials)):
        raise ValueError(f"{kernel} {mode} {path} at {workers} threads\n{output}")

    count = residual = None
    iterations = [""] * trials
    if kernel == "pr":
        logged = [int(n) for n in ROUNDS.findall(output)]
        starts = [i for i, n in enumerate(logged) if n == 0]
        if len(starts) != trials:
            raise ValueError(f"Missing PageRank iterations in {output}")
        iterations = [end - start for start, end in zip(starts, starts[1:] + [len(logged)])]
        if verify:
            measured = RESIDUAL.findall(output)
            if len(measured) != trials:
                raise ValueError(f"Missing PageRank verifier residual in {output}")
            residual = float(measured[-1])
    else:
        match = re.search(COUNTS[kernel], output, re.MULTILINE)
        count = int(match[1]) if match else None
        if count != graph[kernel]:
            raise ValueError(f"Incorrect {kernel} count for {mode} {path}\n{output}")
        if kernel == "cc":
            iterations = [int(n) for n in HOOKING.findall(output)]
            if len(iterations) != trials:
                raise ValueError(f"Missing Connected Components iterations in {output}")
    return times, iterations, count, residual


def modes_for(kernel):
    return ("stock", "equal_vertices", "patched") if kernel == "pr" else ("stock", "patched")


def check_fixtures(stage):
    # The two stars exercise both directions of the skew test. The graph
    # has two triangles and five isolated vertices after loop removal.
    cycle = [(0, 1), (1, 2), (2, 0)]
    skew = ([(25, v) for v in range(1, 21)] + [(1, 20)] +
            [(22, v) for v in range(1, 19)] + [(26, 1), (26, 22)] + [(27, 27)])
    fixtures = [
        ("cycle", cycle, {"vertices": 3, "arcs": 6, "cc": 1, "tc": 1}),
        ("skew", skew, {"vertices": 28, "arcs": 82, "cc": 6, "tc": 2}),
    ]
    for name, edges, graph in fixtures:
        path = f"/tmp/{Path(stage).name}-{name}.el"
        run_node(["sh", "-c", 'cat > "$1"', "sh", path],
                 input_text="".join(f"{u} {v}\n" for u, v in edges))
        try:
            for kernel in ("pr", "cc", "tc") if name == "cycle" else ("cc", "tc"):
                for mode in modes_for(kernel):
                    gap_run(stage, kernel, mode, graph, path, 8, 1, verify=True)
        finally:
            run_node(["rm", "-f", path])
    print("Verified the cycle and the two skewed intersections at 8 threads.", flush=True)


def load_inputs():
    with (REFERENCE / "inputs.csv").open(newline="", encoding="ascii") as source:
        graphs = list(csv.DictReader(source))
    with (REFERENCE / "verification.csv").open(newline="", encoding="ascii") as source:
        expected = {(r["graph"], r["kernel"]): int(r["matched_value"]) for r in csv.DictReader(source)
                    if r["check"] == "result_count" and r["threads"] == "1"}
    for graph in graphs:
        edge_list = Path("data") / (graph["graph"] + ".el")
        with edge_list.open("rb") as each_file:
            if file_digest(each_file, "sha256").hexdigest() != graph["edge_list_sha256"]:
                raise ValueError(f"Input checksum differs from the GAP comparison: {edge_list}")
        for field in ("scale", "vertices", "arcs", "isolates_removed"):
            graph[field] = int(graph[field])
        graph.update({kernel: expected[graph["graph"], kernel] for kernel in COUNTS})
        with edge_list.open("rb") as el, edge_list.with_suffix(".txt").open("rb", buffering=0) as txt:
            if (tuple(map(int, txt.readline().split())) != (graph["vertices"], graph["arcs"])
                    or file_digest(el, "sha256").digest() != file_digest(txt, "sha256").digest()):
                raise ValueError(f"MPI input differs from GAP's edge list: {edge_list}")
    return graphs


def mpi_run(stage, kernel, graph, ranks, trials):
    backend = MPI_BACKENDS[kernel]
    path = f"/data/{graph['graph']}.txt"
    cmd = [MPI, str(ranks), "env", "OMP_NUM_THREADS=1", "OMP_DYNAMIC=FALSE",
           f"{stage}/graphbench", kernel, path, backend, str(ranks), str(trials)]
    if kernel == "pr":
        cmd.append(TOLERANCE)
    rows = list(csv.DictReader(io.StringIO(run_node(cmd))))
    if len(rows) != trials:
        raise ValueError(f"Expected {trials} verified MPI trials for {kernel} {path}")
    for trial, row in enumerate(rows, 1):
        if (row["backend"] != backend or int(row["workers"]) != ranks or int(row["trial"]) != trial
                or int(row["vertices"]) != graph["vertices"]
                or int(row["input_csr_edges"]) != graph["arcs"]
                or (kernel == "pr" and not 0 <= float(row["residual"]) < float(TOLERANCE))
                or (kernel in COUNTS and int(row["result_count"]) != graph[kernel])):
            raise ValueError(f"Unexpected MPI result for {kernel} {path}: {row}")
    return rows


def record_trials(rows, graph, kernel, mode, workers, block, times, iterations):
    for trial, (elapsed, rounds) in enumerate(zip(times, iterations), 1):
        rows.append({"graph": graph["graph"], "kernel": kernel, "mode": mode, "workers": workers,
                     "block": block, "trial": trial, "total_ms": elapsed, "iterations": rounds,
                     "setup_ms": "", "solve_ms": ""})


def summarize(rows, stock_medians=None):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in ("graph", "kernel", "mode", "workers"))
        groups.setdefault(key, []).append(row)
    for (graph, kernel, mode, workers), group in groups.items():
        times = [float(row["total_ms"]) for row in group]
        q1, _, q3 = quantiles(times, method="inclusive")
        center = median(times)
        mpi = mode.startswith("mpi-")
        if stock_medians is None:
            stock = median(row["total_ms"] for row in groups[graph, kernel, "stock", workers])
        else:
            stock = stock_medians[graph, kernel, workers]
        result = {"graph": graph, "kernel": kernel, "mode": mode, "workers": workers,
               "median_ms": f"{center:.6f}", "iqr_ms": f"{q3 - q1:.6f}",
               "block1_median_ms": f"{median(times[:8]):.6f}",
               "block2_median_ms": f"{median(times[8:]):.6f}",
               "speedup_over_gap": f"{stock / center:.6f}",
               "speedup_over_mpi_1": "", "setup_median_ms": "", "setup_iqr_ms": "",
               "solve_median_ms": "", "solve_iqr_ms": "", "solve_speedup_over_gap": ""}
        if mpi:
            one_rank = median(row["total_ms"] for row in groups[graph, kernel, mode, 1])
            result["speedup_over_mpi_1"] = f"{one_rank / center:.6f}"
            for phase in ("setup", "solve"):
                phase_times = [row[f"{phase}_ms"] for row in group]
                lo, phase_center, hi = quantiles(phase_times, method="inclusive")
                result[f"{phase}_median_ms"] = f"{phase_center:.6f}"
                result[f"{phase}_iqr_ms"] = f"{hi - lo:.6f}"
            result["solve_speedup_over_gap"] = f"{stock / median(row['solve_ms'] for row in group):.6f}"
        yield result


def record_mpi_trials(trials, graph, kernel, mode, ranks, block, rows):
    for row in rows:
        total, setup, solve = (float(row[name]) for name in ("total_ms", "setup_ms", "solve_ms"))
        if not (all(math.isfinite(t) and t > 0.0 for t in (total, setup, solve))
                and max(setup, solve) <= total):
            raise ValueError(f"Invalid MPI phase duration for {graph['graph']} {kernel}: {row}")
        trials.append({"graph": graph["graph"], "kernel": kernel, "mode": mode, "workers": ranks,
                       "block": block, "trial": int(row["trial"]), "total_ms": total,
                       "iterations": row["iterations"], "setup_ms": setup, "solve_ms": solve})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", help="Path to the built executables inside the cluster")
    parser.add_argument("--results", type=Path)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--verify-only", action="store_true")
    mode_group.add_argument("--mpi-only", action="store_true")
    # Optional filters for focused reruns, e.g. --kernels pr --no-mpi.
    parser.add_argument("--kernels", default=",".join(MPI_BACKENDS),
                        help="Comma-separated subset of pr,cc,tc (default: all)")
    parser.add_argument("--no-mpi", action="store_true", help="Skip the MPI runs")
    args = parser.parse_args()
    kernels = args.kernels.split(",")
    if not kernels or any(kernel not in MPI_BACKENDS for kernel in kernels):
        parser.error("--kernels takes a comma-separated subset of pr,cc,tc")
    if args.mpi_only and args.no_mpi:
        parser.error("--mpi-only and --no-mpi cannot be combined")
    stock_medians = None
    if args.mpi_only:
        args.results = args.results or Path("results/gap_v1_mpi_phases")
        if args.results.resolve() == Path("results/gap_v1").resolve():
            parser.error("--mpi-only requires a separate results directory")
        archived = Path(__file__).resolve().parent.parent / "results/gap_v1/summary.csv"
        with archived.open(newline="", encoding="ascii") as source:
            stock_medians = {(row["graph"], row["kernel"], int(row["workers"])): float(row["median_ms"])
                             for row in csv.DictReader(source) if row["mode"] == "stock"}
    else:
        args.results = args.results or Path("results/gap_v1")
    graphs = load_inputs()
    if not args.mpi_only:
        check_fixtures(args.stage)
    if args.verify_only:
        graphs = graphs[:1]
    else:
        args.results.mkdir(parents=True, exist_ok=True)

    trials, verification = [], []
    for graph in graphs:
        path = f"/data/{graph['graph']}.el"
        for kernel in kernels:
            modes = modes_for(kernel)
            for threads in (() if args.mpi_only else THREADS):
                pr_rounds = None
                for mode in modes:
                    _, rounds, count, residual = gap_run(args.stage, kernel, mode, graph, path,
                                                          threads, 1, verify=True)
                    if kernel == "pr":
                        if pr_rounds is None:
                            pr_rounds = rounds[0]
                        elif rounds[0] != pr_rounds:
                            raise ValueError("A PageRank schedule changed the iteration count.")
                    verification.append({"graph": graph["graph"], "kernel": kernel, "mode": mode,
                                         "workers": threads, "result_count": count,
                                         "residual": residual, "verified": "PASS"})
                if not args.verify_only:
                    for block, order in enumerate((modes, modes[::-1]), 1):
                        for mode in order:
                            times, rounds, _, _ = gap_run(args.stage, kernel, mode, graph, path,
                                                          threads, 9, verify=(kernel == "cc"))
                            if kernel == "pr" and any(n != pr_rounds for n in rounds):
                                raise ValueError("PageRank iteration count changed in a timed trial.")
                            record_trials(trials, graph, kernel, mode, threads, block,
                                          times[1:], rounds[1:])
            mode = MPI_BACKENDS[kernel]
            for block, order in enumerate(() if args.no_mpi else (RANKS, RANKS[::-1]), 1):
                for ranks in order:
                    rows = mpi_run(args.stage, kernel, graph, ranks, 1 if args.verify_only else 8)
                    if block == 1:
                        verification.append({"graph": graph["graph"], "kernel": kernel, "mode": mode,
                                             "workers": ranks,
                                             "result_count": rows[-1]["result_count"] if kernel in COUNTS else None,
                                             "residual": rows[-1]["residual"] if kernel == "pr" else None,
                                             "verified": "PASS"})
                    if not args.verify_only:
                        record_mpi_trials(trials, graph, kernel, mode, ranks, block, rows)
            workers = ("MPI ranks" if args.mpi_only else
                       "OpenMP threads" if args.no_mpi else "OpenMP threads and MPI ranks")
            print(f"Verified {graph['graph']} {kernel} across {workers}.", flush=True)
        if not args.verify_only:
            write_csv(args.results / "inputs.csv", graphs)
            write_csv(args.results / "verification.csv", verification)
            write_csv(args.results / "trials.csv", trials)
            write_csv(args.results / "summary.csv", list(summarize(trials, stock_medians)))


if __name__ == "__main__":
    main()
