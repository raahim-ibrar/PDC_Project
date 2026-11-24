import csv
import ctypes
import json
import platform
from pathlib import Path
from statistics import median, quantiles

root = Path(__file__).resolve().parents[1]
results = root / "results"
summary = []

for path in sorted(results.glob("*_t[0-9]*.csv")):
    graph = path.stem.rsplit("_t", 1)[0]
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    names = ("serial", "static", "dynamic16384", "dynamic256", "balanced")
    assert len(rows) == 80 and {row["schedule"] for row in rows} == set(names)
    serial_ms = median(float(row["total_ms"]) for row in rows if row["schedule"] == "serial")
    for name in names:
        trials = [row for row in rows if row["schedule"] == name]
        assert {int(row["trial"]) for row in trials} == set(range(1, 17))
        assert len({row["actual_threads"] for row in trials}) == 1
        assert all(0 <= float(row["residual"]) < 1e-4 for row in trials)
        thread_count = int(trials[0]["actual_threads"])
        times = [float(row["total_ms"]) for row in trials]
        speedup = serial_ms / median(times)
        q1, _, q3 = quantiles(times, n=4, method="inclusive")
        summary.append(dict(
            graph=graph, vertices=int(trials[0]["vertices"]), edges=int(trials[0]["edges"]),
            schedule=name, requested_threads=int(trials[0]["requested_threads"]),
            actual_threads=thread_count, median_ms=median(times), iqr_ms=q3 - q1,
            iteration_ms=median(float(row["iteration_ms"]) for row in trials),
            iterations=int(median(int(row["iterations"]) for row in trials)),
            max_residual=max(float(row["residual"]) for row in trials),
            speedup=speedup, efficiency=speedup / thread_count,
        ))

assert len(summary) == 6 * 4 * 5
with (results / "summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
with (results / "thread_diagnostics.csv").open(newline="") as file:
    diagnostics = list(csv.DictReader(file))
for name in names[1:]:
    threads = [r for r in diagnostics if r["schedule"] == name]
    assert len(threads) == int(threads[0]["actual_threads"])
    assert sum(int(r["edges"]) for r in threads) == 800_000 * int(threads[0]["iterations"])


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
        *[(name, ctypes.c_uint64) for name in ("total", "available", "page", "page_free",
                                              "virtual", "virtual_free", "extended")],
    ]


memory = MemoryStatus()
memory.length = ctypes.sizeof(memory)
assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
metadata = dict(os=platform.platform(), ram_gib=round(memory.total / 2**30, 1))
(results / "machine.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

for row in summary:
    if row["vertices"] == 100_000 and row["requested_threads"] == 8:
        print(row["graph"], row["schedule"], round(row["median_ms"], 3), round(row["speedup"], 2))
