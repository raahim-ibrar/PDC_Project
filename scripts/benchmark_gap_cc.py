"""Measure a scheduling-only change to GAP's Shiloach–Vishkin kernel."""

import argparse
import csv
from hashlib import file_digest
from pathlib import Path
import re
from statistics import median, quantiles

from benchmark_gap import GRAPH_STATS, TRIAL_TIME, container
from tune_cluster import write_csv

BIN = "/tmp/noxans-gap-cc"
MODES = {"gap_dynamic": "cc_sv", "vertex_static": "cc_sv_static",
         "edge_balanced": "cc_sv_balanced"}
REFERENCE = Path("results/gap_reference")
RESULTS = Path("results/gap_cc_schedule")
ROUNDS = re.compile(r"^Shiloach-Vishkin took (\d+) iterations$", re.MULTILINE)


def verified(graph, mode, threads):
    output = container([
        f"{BIN}/{MODES[mode]}", "-s", "-f", f"/data/{graph['graph']}.el",
        "-n", "9", "-v", "-a",
    ], threads)
    stats = GRAPH_STATS.search(output)
    if not stats or tuple(map(int, stats.groups())) != (int(graph["vertices"]), int(graph["arcs"]) // 2):
        raise ValueError(f"Loaded a different graph: {graph['graph']} {mode}")
    passes = re.findall(r"^Verification:\s+(PASS|FAIL)[ \t]*$", output, re.MULTILINE)
    times = [1000 * float(t) for t in TRIAL_TIME.findall(output)]
    rounds = [int(n) for n in ROUNDS.findall(output)]
    count = re.search(r"^There are (\d+) components$", output, re.MULTILINE)
    if (passes != ["PASS"] * 9 or len(times) != 9 or len(rounds) != 9 or
            not count or int(count[1]) != graph["components"]):
        raise ValueError(f"Verification failed: {graph['graph']} {mode} {threads}\n{output}")
    # Both executables verified all nine trials, including the discarded warm-up.
    return list(zip(times[1:], rounds[1:]))


def check_directed_fixture(modes):
    container(["sh", "-c", "tail -n +2 /data/triangles.txt > /tmp/noxans-gap-cc-fixture.el"])
    for mode in modes:
        executable = MODES[mode]
        output = container([f"{BIN}/{executable}", "-f", "/tmp/noxans-gap-cc-fixture.el",
                            "-n", "1", "-v", "-a"], 8)
        if "There are 3 components" not in output or not re.search(r"Verification:\s+PASS", output):
            raise ValueError(output)
    print("All selected executables passed the directed fixture at eight threads.", flush=True)


def load_inputs():
    with (REFERENCE / "verification.csv").open(newline="", encoding="ascii") as source:
        expected = {row["graph"]: int(row["matched_value"]) for row in csv.DictReader(source)
                    if row["kernel"] == "cc" and row["threads"] == "1"}
    with (REFERENCE / "inputs.csv").open(newline="", encoding="ascii") as source:
        graphs = list(csv.DictReader(source))
    for graph in graphs:
        name = graph["graph"]
        with (Path("data") / f"{name}.el").open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != graph["edge_list_sha256"]:
                raise ValueError(f"Input checksum differs from the original GAP comparison: {name}")
        graph["components"] = expected[name]
    return graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-control", action="store_true",
                        help="Include equal-vertex OpenMP static at four and eight threads.")
    controls = parser.parse_args().static_control
    results = RESULTS / "static_control" if controls else RESULTS
    results.mkdir(parents=True, exist_ok=True)
    order = tuple(MODES) if controls else ("gap_dynamic", "edge_balanced")
    thread_counts = (4, 8) if controls else (1, 2, 4, 8)
    graphs = load_inputs()
    check_directed_fixture(order)
    write_csv(results / "inputs.csv", graphs)
    trials, summary = [], []
    for graph in graphs:
        for threads in thread_counts:
            samples = {mode: [] for mode in order}
            for block, modes in enumerate((order, order[::-1]), start=1):
                for mode in modes:
                    rows = verified(graph, mode, threads)
                    samples[mode].extend(rows)
                    for trial, (milliseconds, rounds) in enumerate(rows, start=1):
                        trials.append({"graph": graph["graph"], "threads": threads, "mode": mode,
                                       "block": block, "trial": trial, "total_ms": milliseconds,
                                       "hooking_rounds": rounds, "verified": "PASS"})
            baseline = median(t for t, _ in samples["gap_dynamic"])
            for mode, rows in samples.items():
                times, rounds = zip(*rows)
                q1, _, q3 = quantiles(times, method="inclusive")
                elapsed = median(times)
                summary.append({"graph": graph["graph"], "threads": threads, "mode": mode,
                                "median_ms": f"{elapsed:.6f}", "iqr_ms": f"{q3-q1:.6f}",
                                "block1_median_ms": f"{median(times[:8]):.6f}",
                                "block2_median_ms": f"{median(times[8:]):.6f}",
                                "median_hooking_rounds": median(rounds),
                                "speedup_over_gap": f"{baseline/elapsed:.6f}"})
            print(f"{graph['graph']} {threads} threads: {16 * len(order)} verified measurements",
                  flush=True)
        write_csv(results / "summary.csv", summary)
        write_csv(results / "trials.csv", trials)


if __name__ == "__main__":
    main()
