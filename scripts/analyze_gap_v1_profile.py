"""Summarize the stock GAP v1.0 perf profile into CSVs (run from the repository root).

Reads results/gap_v1_profile/raw/ (written by scripts/profile_gap_v1.sh) and writes
hotspots.csv, counters.csv, roofline.csv, stream.csv and karp_flatt.csv next to it.
"""

import csv
from pathlib import Path
import re

RESULTS = Path("results")
RAW = RESULTS / "gap_v1_profile/raw"
OUT = RESULTS / "gap_v1_profile"
GRAPHS = ("gap_kron_65536", "gap_urand_65536", "gap_kron_262144", "gap_urand_262144")
KERNELS = {"pr": "PageRankPull", "cc": "ShiloachVishkin", "tc": "OrderedCount"}
EVENTS = ("cycles", "instructions", "cache-references", "cache-misses", "branches", "branch-misses")
THREADS = 8


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="ascii") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def inputs():
    sizes = {}
    for manifest in ("gap_v1/inputs.csv", "gap_v1_scale18/inputs.csv"):
        with (RESULTS / manifest).open(newline="", encoding="ascii") as source:
            for row in csv.DictReader(source):
                sizes[row["graph"]] = (int(row["vertices"]), int(row["arcs"]))
    return sizes


def trials(kernel, graph):
    return sorted(int(p.stem.rsplit("_n", 1)[1]) for p in RAW.glob(f"gap_{kernel}_{graph}_n*.txt"))


def counters(kernel, graph, n):
    values = {}
    for line in (RAW / f"stat_{kernel}_{graph}_n{n}.csv").read_text().splitlines():
        fields = line.split(",")
        if len(fields) > 2 and fields[2] in EVENTS + ("task-clock",):
            values[fields[2]] = float(fields[0])
    return values


def average_ms(kernel, graph, n):
    text = (RAW / f"gap_{kernel}_{graph}_n{n}.txt").read_text()
    return 1000 * float(re.search(r"^Average Time:\s+([0-9.]+)", text, re.MULTILINE)[1])


def pr_iterations(graph):
    text = (RAW / f"gap_pr_{graph}_n1.txt").read_text()
    return len(re.findall(r"^\s*\d+\s+[0-9]+\.[0-9]+\s*$", text, re.MULTILINE))


def share(lines, pattern):
    return sum(float(m[1]) for line in lines for m in [re.match(r"\s*([0-9.]+)%\s+(.*)", line)]
               if m and re.search(pattern, m[2]))


def main():
    sizes = inputs()
    hotspots, counter_rows, roofline = [], [], []
    for graph in GRAPHS:
        for kernel, function in KERNELS.items():
            symbols = (RAW / f"hot_symbol_{kernel}_{graph}.txt").read_text().splitlines()
            lines = [l for l in (RAW / f"hot_line_{kernel}_{graph}.txt").read_text().splitlines() if "%" in l]
            source = [re.match(r"\s*([0-9.]+)%\s+(\S+)", l).groups() for l in lines
                      if re.search(rf"\b{kernel}\.cc:\d+", l)]
            hotspots.append({
                "graph": graph, "kernel": kernel, "function": function,
                "kernel_function_pct": f"{share(symbols, function):.2f}",
                "openmp_runtime_pct": f"{share(lines, r'libgomp'):.2f}",
                "top_line": source[0][1], "top_line_pct": source[0][0],
                "second_line": source[1][1], "second_line_pct": source[1][0],
                "trials_sampled": trials(kernel, graph)[-1],
            })
            # Kernel-only counters per trial: (n-trial run - 1-trial run) / (n - 1).
            one, n = trials(kernel, graph)
            low, high = counters(kernel, graph, one), counters(kernel, graph, n)
            per = {e: (high[e] - low[e]) / (n - one) for e in EVENTS}
            counter_rows.append({
                "graph": graph, "kernel": kernel, "threads": THREADS,
                "gap_average_trial_ms": f"{average_ms(kernel, graph, n):.3f}",
                "cycles_per_trial": f"{per['cycles']:.0f}",
                "instructions_per_trial": f"{per['instructions']:.0f}",
                "ipc": f"{per['instructions'] / per['cycles']:.2f}",
                "cache_miss_pct": f"{100 * per['cache-misses'] / per['cache-references']:.2f}",
                "branch_miss_pct": f"{100 * per['branch-misses'] / per['branches']:.2f}",
            })
        # PageRank Roofline: per iteration, one add per arc and about five flops per vertex
        # (divide, multiply, add, subtract, error add); compulsory traffic is a 4-byte neighbor ID
        # plus a 4-byte contribution gather per arc, and 32 bytes per vertex (scores, contributions,
        # two 8-byte row offsets). The working set is the CSR (4 B/arc + 8 B/vertex) plus the two
        # float vertex arrays.
        vertices, arcs = sizes[graph]
        n = trials("pr", graph)[-1]
        iterations = pr_iterations(graph)
        ms_per_iteration = average_ms("pr", graph, n) / iterations
        flops = arcs + 5 * vertices
        traffic = 8 * arcs + 32 * vertices
        roofline.append({
            "graph": graph, "vertices": vertices, "arcs": arcs, "iterations": iterations,
            "ms_per_iteration": f"{ms_per_iteration:.4f}",
            "flops_per_iteration": flops, "bytes_per_iteration": traffic,
            "arithmetic_intensity": f"{flops / traffic:.4f}",
            "achieved_gflops": f"{flops / ms_per_iteration / 1e6:.2f}",
            "effective_gbps": f"{traffic / ms_per_iteration / 1e6:.1f}",
            "working_set_mib": f"{(4 * arcs + 16 * vertices) / 2**20:.1f}",
        })
    stream = []
    for line in (RAW / "stream.csv").read_text().splitlines():
        fields = line.split(",")
        stream.append(dict(zip(fields[0::2], fields[1::2])))
    bandwidth = float(next(r for r in stream if r["threads"] == str(THREADS))["triad_GBps"])
    for row in roofline:
        row["stream_triad_gbps"] = f"{bandwidth:.2f}"
        row["dram_roof_gflops"] = f"{float(row['arithmetic_intensity']) * bandwidth:.2f}"
    # Karp-Flatt experimental serial fraction e = (1/S - 1/p) / (1 - 1/p) for stock GAP.
    with (RESULTS / "gap_v1/summary.csv").open(newline="", encoding="ascii") as source:
        stock = {(r["graph"], r["kernel"], int(r["workers"])): float(r["median_ms"])
                 for r in csv.DictReader(source) if r["mode"] == "stock"}
    karp = []
    for graph in GRAPHS[:2]:
        for kernel in KERNELS:
            for p in (2, 4, 8):
                speedup = stock[graph, kernel, 1] / stock[graph, kernel, p]
                karp.append({"graph": graph, "kernel": kernel, "threads": p,
                             "speedup": f"{speedup:.2f}",
                             "karp_flatt_serial_fraction": f"{(1 / speedup - 1 / p) / (1 - 1 / p):.3f}"})
    write("hotspots.csv", hotspots)
    write("counters.csv", counter_rows)
    write("roofline.csv", roofline)
    write("stream.csv", stream)
    write("karp_flatt.csv", karp)
    for name in ("hotspots.csv", "counters.csv", "roofline.csv", "stream.csv"):
        print(f"== {name}\n" + (OUT / name).read_text())


if __name__ == "__main__":
    main()
