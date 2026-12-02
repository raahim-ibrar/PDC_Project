"""Check the GAP v1.0 report tables and counts against archived and phased CSVs.

Run from the repository root: python3 scripts/check_report.py
Uses only the standard library and exits with status 1 if any check fails.
"""

import csv
import re
import sys
from pathlib import Path

from benchmark_gap_v1 import MPI_BACKENDS, RANKS, summarize
from compare_gap_mpi import PHASES, compare, index, read_rows

ROOT = Path(__file__).resolve().parent.parent
GRAPHS = {"Kron 14": "gap_kron_16384", "Urand 14": "gap_urand_16384",
          "Kron 16": "gap_kron_65536", "Urand 16": "gap_urand_65536"}
KERNELS = {"PageRank": "pr", "Components": "cc", "Triangles": "tc"}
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

def report_table(header):
    lines = report.splitlines()
    start = lines.index(header) + 2
    table_rows = []
    for line in lines[start:]:
        if not line.startswith("| "):
            break
        table_rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return table_rows


phase_rows = read_rows(PHASES / "summary.csv")
phase_data = index(phase_rows)
matched, best, sanity = compare(rows, phase_rows)
for name, computed_rows in (("comparison", matched), ("best", best), ("sanity", sanity)):
    check(f"{name}.csv", read_rows(PHASES / f"{name}.csv"),
          [{key: str(value) for key, value in row.items()} for row in computed_rows])

raw = read_rows(PHASES / "trials.csv")
for trial in raw:
    for field in ("workers", "block", "trial"):
        trial[field] = int(trial[field])
    for field in ("total_ms", "setup_ms", "solve_ms"):
        trial[field] = float(trial[field])
expected_trials = {(row["graph"], row["kernel"], row["mode"], int(row["workers"]), block, trial)
                   for row in phase_rows for block in (1, 2) for trial in range(1, 9)}
observed_trials = [(r["graph"], r["kernel"], r["mode"], r["workers"], r["block"], r["trial"])
                   for r in raw]
check("MPI trial identities", sorted(observed_trials), sorted(expected_trials))
stock_medians = {(graph, kernel, n): float(row["median_ms"])
                 for (graph, kernel, mode, n), row in data.items() if mode == "stock"}
phase_recomputed = [{key: str(value) for key, value in row.items()}
                    for row in summarize(raw, stock_medians)]
check("MPI medians, IQRs and ratios", phase_data, index(phase_recomputed))
verification_rows = read_rows(PHASES / "verification.csv")
check("MPI verification", {key: row["verified"] for key, row in index(verification_rows).items()},
      {key: "PASS" for key in phase_data})
for row in rows:
    if row["mode"].startswith("mpi-"):
        graph, kernel, n = row["graph"], row["kernel"], int(row["workers"])
        check(f"Archived MPI ratio {graph} {kernel} {n}", row["speedup_over_gap"],
              f"{ms(graph, kernel, 'stock', n) / float(row['median_ms']):.6f}")

def matched_cell(row):
    values = " / ".join(f3(float(row[f])) for f in ("gap_ms", "mpi_solve_ms", "mpi_total_ms"))
    ratios = " / ".join(f"{float(row[f]):.2f}×" for f in ("gap_over_mpi_solve", "gap_over_mpi_total"))
    return values + "<br>" + ratios


by_match = {(r["graph"], r["kernel"], r["workers"]): r for r in matched}
check("Table 3 matched worker comparisons",
      report_table("| Graph | Kernel | 1T / 1R | 2T / 2R | 4T / 4R |"),
      [[label, name, *(matched_cell(by_match[graph, kernel, n]) for n in RANKS)]
       for label, graph in GRAPHS.items() for name, kernel in KERNELS.items()])

by_best = {(r["graph"], r["kernel"]): r for r in best}
best_expected = []
for label, graph in GRAPHS.items():
    for name, kernel in KERNELS.items():
        row = by_best[graph, kernel]
        gap = f"{float(row['gap_ms']):.3f} ({row['gap_threads']}T)"
        solve = f"{float(row['mpi_solve_ms']):.3f} ({row['mpi_solve_ranks']}R)"
        total = f"{float(row['mpi_total_ms']):.3f} ({row['mpi_total_ranks']}R)"
        ratios = f"{float(row['gap_over_mpi_solve']):.2f}× / {float(row['gap_over_mpi_total']):.2f}×"
        best_expected.append([label, name, gap, solve, total, ratios])
check("Table 4 best-time comparisons",
      report_table("| Graph | Kernel | Stock GAP | MPI solve | MPI total | GAP / MPI (S / T) |"),
      best_expected)

# Table 5: PageRank control.
control_rows = []
for line in report.splitlines():
    match = re.match(r"\| (Kron|Urand) (\d+) \| (\d) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", line)
    if match:
        graph, threads = GRAPHS[f"{match[1]} {match[2]}"], int(match[3])
        control_rows.append((graph, threads))
        check(f"Table 5 {graph} {threads}T", list(match.groups()[3:]),
              [f3(ms(graph, "pr", mode, threads)) for mode in ("stock", "equal_vertices", "patched")])
check("Table 5 rows", sorted(control_rows), expected_threads)

efficiency_expected = []
for label, graph in GRAPHS.items():
    for name, kernel in KERNELS.items():
        stock_one = ms(graph, kernel, "stock", 1)
        cells = []
        for mode in ("stock", "patched"):
            one_thread = ms(graph, kernel, mode, 1)
            cells.append(" / ".join(f"{one_thread / ms(graph, kernel, mode, n) / n:.0%}"
                                    for n in THREADS[1:]))
        solve_times = [float(phase_data[graph, kernel, MPI_BACKENDS[kernel], str(n)]["solve_median_ms"])
                       for n in RANKS]
        cells.append(" / ".join(f"{stock_one / solve / n:.0%}"
                                for n, solve in zip(RANKS, solve_times)))
        efficiency_expected.append([label, name, *cells])
check("Parallel efficiency",
      report_table("| Graph | Kernel | Stock GAP 2/4/8T | Patched GAP 2/4/8T | MPI 1/2/4R |"),
      efficiency_expected)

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
check("Configurations", len(rows), 148)

if failures:
    print("FAILED", *failures, sep="\n")
    sys.exit(1)
print("PASS: REPORT.md Tables 2 through 5 and 12 parallel efficiency rows match the CSVs.")
print("PASS: 36 matched comparisons, 12 best comparisons, 576 MPI trials, and 36 verified configurations.")
