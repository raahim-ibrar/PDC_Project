"""Check REPORT.md's GAP v1.0 tables and counts against results/gap_v1/summary.csv.

Run from the repository root: python3 scripts/check_report.py
Uses only the standard library and exits with status 1 if any check fails.
"""

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRAPHS = {"Kron 14": "gap_kron_16384", "Urand 14": "gap_urand_16384",
          "Kron 16": "gap_kron_65536", "Urand 16": "gap_urand_65536"}
KERNELS = {"PageRank": "pr", "Components": "cc", "Triangles": "tc"}
MPI_MODE = {"pr": "mpi-fused", "cc": "mpi-sparse", "tc": "mpi-adaptive"}
THREADS = (1, 2, 4, 8)
SHOWN_THREADS = (4, 8)

with (ROOT / "results/gap_v1/summary.csv").open(newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
data = {(r["graph"], r["kernel"], r["mode"], int(r["workers"])): r for r in rows}
report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
failures = []


def ms(graph, kernel, mode, workers):
    return float(data[(graph, kernel, mode, workers)]["median_ms"])


def check(label, reported, computed):
    if reported != computed:
        failures.append(f"{label}: report says {reported}, data gives {computed}")


def f3(value):
    return f"{value:.3f}"


def mentions(text):
    if text not in report:
        failures.append(f"Expected text not found in REPORT.md: {text!r}")


# Table 2: GAP -> patched medians and speedups.
direct_rows = []
for line in report.splitlines():
    match = re.match(r"\| (Kron|Urand) (\d+) \| (\d) \| (.+→.+) \|$", line)
    if not match:
        continue
    graph, threads = GRAPHS[f"{match[1]} {match[2]}"], int(match[3])
    direct_rows.append((graph, threads))
    cells = [cell.strip() for cell in match[4].split("|")]
    check(f"Table 2 {graph} {threads}T column count", len(cells), len(KERNELS))
    for kernel, cell in zip(KERNELS.values(), cells):
        row = data[(graph, kernel, "patched", threads)]
        expected = (f"{f3(ms(graph, kernel, 'stock', threads))} → "
                    f"{f3(float(row['median_ms']))} ({float(row['speedup_over_gap']):.2f}×)")
        check(f"Table 2 {graph} {kernel} {threads}T", cell, expected)
expected_threads = sorted((graph, threads) for graph in GRAPHS.values() for threads in SHOWN_THREADS)
check("Table 2 rows", sorted(direct_rows), expected_threads)

# Table 3: GAP 4T and MPI 1/2/4 ranks with scaling.
mpi_rows = []
for line in report.splitlines():
    match = re.match(r"\| (Kron|Urand) (\d+) \| (PageRank|Components|Triangles) \| ([\d.]+) \| "
                     r"([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)× / (\d+)% \|", line)
    if not match:
        continue
    graph, kernel = GRAPHS[f"{match[1]} {match[2]}"], KERNELS[match[3]]
    mpi_rows.append((graph, kernel))
    mode = MPI_MODE[kernel]
    scaling = float(data[(graph, kernel, mode, 4)]["speedup_over_mpi_1"])
    check(f"Table 3 {graph} {kernel}", list(match.groups()[3:]),
          [f3(ms(graph, kernel, "stock", 4))] + [f3(ms(graph, kernel, mode, r)) for r in (1, 2, 4)]
          + [f"{scaling:.2f}", str(round(scaling / 4 * 100))])
check("Table 3 rows", sorted(mpi_rows),
      sorted((graph, kernel) for graph in GRAPHS.values() for kernel in KERNELS.values()))

# Table 4: PageRank control.
control_rows = []
for line in report.splitlines():
    match = re.match(r"\| (Kron|Urand) (\d+) \| (\d) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", line)
    if match:
        graph, threads = GRAPHS[f"{match[1]} {match[2]}"], int(match[3])
        control_rows.append((graph, threads))
        check(f"Table 4 {graph} {threads}T", list(match.groups()[3:]),
              [f3(ms(graph, "pr", mode, threads)) for mode in ("stock", "equal_vertices", "patched")])
check("Table 4 rows", sorted(control_rows), expected_threads)

# Counts quoted in the text.
for kernel in KERNELS.values():
    cases = [(g, t) for g in GRAPHS.values() for t in THREADS]
    lower = sum(ms(g, kernel, "patched", t) < ms(g, kernel, "stock", t) for g, t in cases)
    both = sum(all(float(data[(g, kernel, "patched", t)][block]) < float(data[(g, kernel, "stock", t)][block])
                   for block in ("block1_median_ms", "block2_median_ms")) for g, t in cases)
    mentions(f"lower in {lower} of 16 cases, with a lower median in both blocks in {both}")

clear = []
for kernel in ("pr", "cc", "tc"):
    count = 0
    for graph in GRAPHS.values():
        for threads in THREADS:
            stock, patched = data[(graph, kernel, "stock", threads)], data[(graph, kernel, "patched", threads)]
            margin = max(float(stock["iqr_ms"]), float(patched["iqr_ms"]))
            count += float(stock["median_ms"]) - float(patched["median_ms"]) > margin
    clear.append(count)
mentions(f"in {clear[0]} of 16 PageRank cases, {clear[1]} of 16 Components cases, and {clear[2]} of 16 Triangles cases")

equal_slower = sum(ms(g, "pr", "equal_vertices", t) > ms(g, "pr", "stock", t) for g in GRAPHS.values() for t in THREADS)
mentions(f"The equal-vertex control was slower than unmodified GAP in {equal_slower} of 16 cases")
edge_better = sum(ms(g, "pr", "patched", t) < ms(g, "pr", "equal_vertices", t) for g in GRAPHS.values() for t in THREADS)
mentions(f"lowered the median compared with equal vertices in {edge_better} of 16 cases")
mpi_lower = sum(ms(g, k, MPI_MODE[k], 4) < ms(g, k, MPI_MODE[k], 1) for g in GRAPHS.values() for k in MPI_MODE)
mentions(f"Four ranks lowered the median relative to one rank in {mpi_lower} of 12 cases")
check("Configurations", len(rows), 148)

if failures:
    print("FAILED", *failures, sep="\n")
    sys.exit(1)
print("REPORT.md Tables 2 through 4 and benchmark counts match results/gap_v1/summary.csv.")
