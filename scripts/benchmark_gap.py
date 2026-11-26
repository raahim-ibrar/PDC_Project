"""Compare official GAP and Noxans on identical GAP-generated inputs."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
from statistics import median, quantiles
import subprocess

from benchmark_cluster import COMPOSE
from tune_cluster import write_csv

GAP = "/tmp/noxans-gapbs"
NOXANS = "/tmp/noxans-gap-build/graphbench"
TOLERANCE = "1e-4"
KERNELS = {"pr": ("pr_spmv", ("omp",)), "cc": ("cc_sv", ("omp-csr",)),
           "tc": ("tc", ("omp-csr", "omp-degree"))}
GRAPH_STATS = re.compile(r"Graph has (\d+) nodes and (\d+) undirected edges")
TRIAL_TIME = re.compile(r"^Trial Time:\s+([\d.]+)$", re.MULTILINE)


def container(command, threads=1):
    return subprocess.run(
        COMPOSE + ["env", f"OMP_NUM_THREADS={threads}", "OMP_DYNAMIC=FALSE", *command],
        check=True, text=True, stdout=subprocess.PIPE, timeout=300,
    ).stdout


def generate(family, scale):
    name = f"gap_{family}_{1 << scale}"
    raw = f"/tmp/{name}.el"
    log = container([f"{GAP}/converter", "-g" if family == "kron" else "-u", str(scale), "-e", raw])
    original = GRAPH_STATS.search(log)
    if not original:
        raise ValueError(f"Missing GAP generator graph statistics for {name}.")
    original_vertices, original_edges = map(int, original.groups())
    arcs = {tuple(map(int, line.split())) for line in container(["cat", raw]).splitlines()}
    if (len(arcs) != 2 * original_edges or
            any(u == v or (v, u) not in arcs for u, v in arcs)):
        raise ValueError(f"Expected a simple symmetric edge list from the GAP generator for {name}.")

    # Keep the same edges and compact away isolates for both tools. On these
    # graphs GAP and Noxans apply the same PageRank update at each vertex.
    vertices = sorted({u for u, _ in arcs})
    ids = {vertex: index for index, vertex in enumerate(vertices)}
    edge_list = Path("data") / f"{name}.el"
    text_graph = edge_list.with_suffix(".txt")
    with edge_list.open("w", encoding="ascii", newline="\n") as gap:
        with text_graph.open("w", encoding="ascii", newline="\n") as noxans:
            noxans.write(f"{len(ids)} {len(arcs)}\n")
            for u, v in sorted(arcs):
                line = f"{ids[u]} {ids[v]}\n"
                gap.write(line)
                noxans.write(line)
    with edge_list.open("rb") as graph_file:
        digest = hashlib.file_digest(graph_file, "sha256").hexdigest()
    return {"graph": name, "scale": scale, "vertices": len(ids), "arcs": len(arcs),
            "isolates_removed": original_vertices - len(ids), "edge_list_sha256": digest}


def run_gap(graph, kernel, workers, trials, verify=False):
    executable, _ = KERNELS[kernel]
    command = [f"{GAP}/{executable}", "-s", "-f", f"/data/{graph['graph']}.el", "-n", str(trials)]
    if kernel == "pr":
        command += ["-t", TOLERANCE, "-i", "1000"]
    if verify:
        command += ["-v", "-a"]
        if kernel == "pr":
            command.append("-l")
    output = container(command, workers)
    stats = GRAPH_STATS.search(output)
    if not stats or tuple(map(int, stats.groups())) != (graph["vertices"], graph["arcs"] // 2):
        raise ValueError("GAP loaded a different graph.")
    times = [1000 * float(t) for t in TRIAL_TIME.findall(output)]
    if len(times) != trials or (verify and not re.search(r"Verification:\s+PASS", output)):
        raise ValueError(output)
    return times, output


def run_noxans(graph, kernel, mode, workers, trials):
    command = [NOXANS, kernel, f"/data/{graph['graph']}.txt", mode, str(workers), str(trials)]
    if kernel == "pr":
        command.append(TOLERANCE)
    output = container(command, workers)
    rows = list(csv.DictReader(io.StringIO(output)))
    if len(rows) != trials or any(
        (int(row["vertices"]), int(row["input_csr_edges"])) != (graph["vertices"], graph["arcs"])
        for row in rows
    ):
        raise ValueError(output)
    return rows


def verify_pair(graph, kernel, workers):
    _, output = run_gap(graph, kernel, workers, 1, verify=True)
    if kernel == "pr":
        logged = re.findall(r"^\s*(\d+)\s+[0-9]+\.[0-9]+[ \t]*$", output, re.MULTILINE)
        reference = len(logged)
        field = "iterations"
        if reference == 0:
            raise ValueError(output)
    else:
        pattern = r"There are (\d+) components" if kernel == "cc" else r"^(\d+) triangles$"
        result = re.search(pattern, output, re.MULTILINE)
        if not result:
            raise ValueError(output)
        reference = int(result[1])
        field = "result_count"
    for mode in KERNELS[kernel][1]:
        row, = run_noxans(graph, kernel, mode, workers, 1)
        if int(row[field]) != reference:
            raise ValueError(f"{graph['graph']} {mode}: {field} differs from GAP.")
    return {"graph": graph["graph"], "kernel": kernel, "threads": workers,
            "check": field, "matched_value": reference}


def benchmark(graph, kernel, workers):
    modes = ("gap", *KERNELS[kernel][1])
    raw = []
    for block, order in enumerate((modes, modes[::-1]), start=1):
        for mode in order:
            if mode == "gap":
                # GAP includes every trial in its output. Discard the warm-up.
                values = run_gap(graph, kernel, workers, 9)[0][1:]
            else:
                values = [float(row["total_ms"]) for row in run_noxans(graph, kernel, mode, workers, 8)]
            for trial, elapsed_ms in enumerate(values, start=1):
                raw.append({"graph": graph["graph"], "kernel": kernel, "threads": workers,
                            "mode": mode, "block": block, "trial": trial, "total_ms": elapsed_ms})
    baseline = median(row["total_ms"] for row in raw if row["mode"] == "gap")
    summary = []
    for mode in modes:
        values = [row["total_ms"] for row in raw if row["mode"] == mode]
        center = median(values)
        q1, _, q3 = quantiles(values, method="inclusive")
        summary.append({"graph": graph["graph"], "kernel": kernel, "threads": workers,
                        "mode": mode, "median_ms": f"{center:.6f}", "iqr_ms": f"{q3-q1:.6f}",
                        "speedup_over_gap": f"{baseline/center:.6f}"})
    return raw, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    graphs = [generate(family, scale) for scale in (14, 16) for family in ("kron", "urand")]
    write_csv(args.results / "inputs.csv", graphs)
    raw, summaries, verification = [], [], []
    for graph in graphs:
        for kernel in KERNELS:
            for workers in (1, 4):
                verification.append(verify_pair(graph, kernel, workers))
                trials, summary = benchmark(graph, kernel, workers)
                raw.extend(trials)
                summaries.extend(summary)
            print(f"Verified and timed {graph['graph']} {kernel} at 1 and 4 threads", flush=True)
        write_csv(args.results / "trials.csv", raw)
        write_csv(args.results / "summary.csv", summaries)
        write_csv(args.results / "verification.csv", verification)


if __name__ == "__main__":
    main()
