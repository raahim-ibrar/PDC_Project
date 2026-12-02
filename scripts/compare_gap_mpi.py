"""Compare MPI phase measurements with the archived stock GAP OpenMP medians."""

import csv
from pathlib import Path

from benchmark_gap_v1 import MPI_BACKENDS, RANKS, THREADS
from tune_cluster import write_csv

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "results/gap_v1/summary.csv"
PHASES = ROOT / "results/gap_v1_mpi_phases"
KEY = ("graph", "kernel", "mode", "workers")


def read_rows(path):
    with path.open(newline="", encoding="ascii") as source:
        return list(csv.DictReader(source))


def index(rows):
    result = {tuple(row[field] for field in KEY): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate benchmark configuration")
    return result


def compare(archive_rows, mpi_rows):
    archive = index(archive_rows)
    mpi = index(mpi_rows)
    old_mpi_keys = {key for key in archive if key[2].startswith("mpi-")}
    if set(mpi) != old_mpi_keys or len(mpi) != 36:
        raise ValueError("Expected the 36 archived MPI configurations")

    matched, best, sanity = [], [], []
    for graph, kernel, mode in dict.fromkeys(key[:3] for key in mpi):
        if mode != MPI_BACKENDS[kernel]:
            raise ValueError(f"Unexpected MPI backend {mode}")
        stock = {n: archive[graph, kernel, "stock", str(n)] for n in THREADS}
        runs = {n: mpi[graph, kernel, mode, str(n)] for n in RANKS}
        for n, row in runs.items():
            gap = float(stock[n]["median_ms"])
            total, solve = (float(row[field]) for field in ("median_ms", "solve_median_ms"))
            identity = {"graph": graph, "kernel": kernel, "workers": n}
            matched.append({**identity, "gap_ms": stock[n]["median_ms"],
                            "mpi_solve_ms": row["solve_median_ms"], "mpi_total_ms": row["median_ms"],
                            "gap_over_mpi_solve": f"{gap / solve:.6f}",
                            "gap_over_mpi_total": f"{gap / total:.6f}"})
            old = archive[graph, kernel, mode, str(n)]
            previous = float(old["median_ms"])
            delta = total - previous
            threshold = max(float(old["iqr_ms"]), float(row["iqr_ms"]))
            sanity.append({**identity, "old_total_ms": old["median_ms"],
                           "new_total_ms": row["median_ms"], "signed_delta_ms": f"{delta:.6f}",
                           "old_iqr_ms": old["iqr_ms"], "new_iqr_ms": row["iqr_ms"],
                           "threshold_ms": f"{threshold:.6f}",
                           "flagged": "YES" if abs(delta) > threshold else "NO"})
        gap_n = min(stock, key=lambda n: float(stock[n]["median_ms"]))
        solve_n = min(runs, key=lambda n: float(runs[n]["solve_median_ms"]))
        total_n = min(runs, key=lambda n: float(runs[n]["median_ms"]))
        gap_ms = stock[gap_n]["median_ms"]
        solve_ms = runs[solve_n]["solve_median_ms"]
        total_ms = runs[total_n]["median_ms"]
        best.append({"graph": graph, "kernel": kernel, "gap_threads": gap_n, "gap_ms": gap_ms,
                     "mpi_solve_ranks": solve_n, "mpi_solve_ms": solve_ms,
                     "mpi_total_ranks": total_n, "mpi_total_ms": total_ms,
                     "gap_over_mpi_solve": f"{float(gap_ms) / float(solve_ms):.6f}",
                     "gap_over_mpi_total": f"{float(gap_ms) / float(total_ms):.6f}"})
    return matched, best, sanity


def fill_archive_ratios(rows):
    archive = index(rows)
    for row in rows:
        if row["mode"].startswith("mpi-"):
            gap = archive[row["graph"], row["kernel"], "stock", row["workers"]]
            row["speedup_over_gap"] = f"{float(gap['median_ms']) / float(row['median_ms']):.6f}"


def main():
    archive_rows = read_rows(ARCHIVE)
    matched, best, sanity = compare(archive_rows, read_rows(PHASES / "summary.csv"))
    for name, rows in (("comparison.csv", matched), ("best.csv", best), ("sanity.csv", sanity)):
        write_csv(PHASES / name, rows)
    fill_archive_ratios(archive_rows)
    write_csv(ARCHIVE, archive_rows)
    print(f"{len(matched)} matched comparisons, {len(best)} best comparisons, "
          f"{sum(row['flagged'] == 'YES' for row in sanity)} flagged total-time changes.")


if __name__ == "__main__":
    main()
