"""Check every table and quoted count in REPORT.md against the result CSVs.

Run from the repository root: python3 scripts/check_report.py
Uses only the standard library and exits with status 1 if any check fails.
The expected values are recomputed here independently of the report renderer.
"""

import csv
import math
import sys
from pathlib import Path
from statistics import median

from benchmark_gap_v1 import summarize
from compare_gap_mpi import PHASES, compare, index, read_rows

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
GRAPHS = {"Kron 14": "gap_kron_16384", "Urand 14": "gap_urand_16384",
          "Kron 16": "gap_kron_65536", "Urand 16": "gap_urand_65536"}
KERNELS = {"PageRank": "pr", "Components": "cc", "Triangles": "tc"}
THREADS = (1, 2, 4, 8)
HYBRID_CONFIGS = ((1, 2), (2, 2), (4, 2), (2, 4))
SWEEP = ((1, 1), (2, 1), (4, 1)) + HYBRID_CONFIGS
report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
failures = []


def load(path, *keys):
    rows = read_rows(RESULTS / path)
    return rows, {tuple(row[key] for key in keys): row for row in rows}


gap_rows, gap = load("gap_v1/summary.csv", "graph", "kernel", "mode", "workers")
_, inputs = load("gap_v1/inputs.csv", "graph")
phase_rows, phase = load("gap_v1_mpi_phases/summary.csv", "graph", "kernel", "workers")
_, hybrid = load("gap_v1_hybrid/summary.csv", "graph", "kernel", "ranks", "threads")
_, hybrid_checks = load("gap_v1_hybrid/verification.csv", "graph", "kernel", "ranks", "threads")
_, stability = load("gap_v1_hybrid/cc_stability.csv", "graph")
_, pr_v2 = load("gap_v1_pr_overdecomp/summary.csv", "graph", "kernel", "mode", "workers")
_, pr_v2_checks = load("gap_v1_pr_overdecomp/verification.csv", "graph", "kernel", "mode", "workers")


def check(label, reported, computed):
    if reported != computed:
        failures.append(f"{label}:\n  report: {reported}\n  data:   {computed}")


def mentions(text):
    if text not in report:
        failures.append(f"Expected text not found in REPORT.md: {text!r}")


def report_table(header):
    """Return the body rows of the Markdown table whose header row is `header`."""
    lines = report.splitlines()
    if header not in lines:
        failures.append(f"Table header not found: {header}")
        return []
    rows = []
    for line in lines[lines.index(header) + 2:]:
        if not line.startswith("| "):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def stock(graph, kernel, threads):
    return float(gap[graph, kernel, "stock", str(threads)]["median_ms"])


def r1(graph, kernel, ranks):
    return float(phase[graph, kernel, str(ranks)]["solve_median_ms"])


def hyb(graph, kernel, ranks, threads, field="solve_median_ms"):
    return float(hybrid[graph, kernel, str(ranks), str(threads)][field])


def solve(graph, kernel, ranks, threads):
    return r1(graph, kernel, ranks) if threads == 1 else hyb(graph, kernel, ranks, threads)


def ratio(value):
    return f"{value:.2f}×"


def span(values):
    return f"{min(values):.2f}–{max(values):.2f}×"


def pct_span(values):
    return f"{min(values):.0%}–{max(values):.0%}"


def geomean(values):
    values = list(values)
    return math.exp(sum(map(math.log, values)) / len(values))


# --- Archived MPI phase study (the R x 1 points): CSVs must agree with their raw trials.
matched, best, sanity = compare(gap_rows, phase_rows)
for name, computed_rows in (("comparison", matched), ("best", best), ("sanity", sanity)):
    check(f"{name}.csv", read_rows(PHASES / f"{name}.csv"),
          [{key: str(value) for key, value in row.items()} for row in computed_rows])
raw = read_rows(PHASES / "trials.csv")
for trial in raw:
    for field in ("workers", "block", "trial"):
        trial[field] = int(trial[field])
    for field in ("total_ms", "setup_ms", "solve_ms"):
        trial[field] = float(trial[field])
stock_medians = {(g, k, int(n)): float(row["median_ms"])
                 for (g, k, mode, n), row in gap.items() if mode == "stock"}
check("R×1 medians, IQRs and ratios", index(phase_rows),
      index([{key: str(value) for key, value in row.items()} for row in summarize(raw, stock_medians)]))

# --- Hybrid summary must agree with its raw trials.
trials = read_rows(RESULTS / "gap_v1_hybrid/trials.csv")
groups = {}
for row in trials:
    groups.setdefault((row["graph"], row["kernel"], row["ranks"], row["threads"]), []).append(row)
check("Hybrid trial count", len(trials), 48 * 16)
for key, group in groups.items():
    for phase_name in ("total", "setup", "solve"):
        times = sorted(float(row[f"{phase_name}_ms"]) for row in group)
        check(f"Hybrid {phase_name} median {key}", f"{median(times):.6f}",
              hybrid[key][f"{phase_name}_median_ms"])

# --- Table 1: inputs.
check("Table 1 inputs", report_table("| Graph | Active vertices | Stored arcs | Components | Triangles |"),
      [[label, f"{int(inputs[g,]['vertices']):,}", f"{int(inputs[g,]['arcs']):,}",
        f"{int(inputs[g,]['cc']):,}", f"{int(inputs[g,]['tc']):,}"] for label, g in GRAPHS.items()])

# --- Table 2: PageRank v1 and v2 speedups.
v1 = {(g, t): stock(g, "pr", t) / float(gap[g, "pr", "patched", str(t)]["median_ms"])
      for g in GRAPHS.values() for t in THREADS}
v2 = {(g, t): float(pr_v2[g, "pr", "stock", str(t)]["median_ms"]) /
      float(pr_v2[g, "pr", "patched", str(t)]["median_ms"]) for g in GRAPHS.values() for t in THREADS}
check("Table 2 PageRank v1/v2",
      report_table("| Graph | v1 1T | v1 2T | v1 4T | v1 8T | v2 1T | v2 2T | v2 4T | v2 8T |"),
      [[label, *(ratio(v1[g, t]) for t in THREADS), *(ratio(v2[g, t]) for t in THREADS)]
       for label, g in GRAPHS.items()])
mentions(f"geometric mean {geomean(v1.values()):.3f}, worst {min(v1.values()):.2f}×")
mentions(f"Version 2 reached a geometric mean of {geomean(v2.values()):.3f} (worst {min(v2.values()):.2f}×)")
mentions(f"beat v1 in {sum(v2[g, t] > v1[g, t] for g in GRAPHS.values() for t in (4, 8))} of 8 cells")

# PageRank K pilot and same-session stock drift.
pilot = {}
for row in read_rows(RESULTS / "gap_v1_pr_overdecomp/pilot_k.csv"):
    pilot.setdefault((row["graph"], row["threads"], row["variant"]), []).append(float(row["ms"]))
cells = {key[:2] for key in pilot}
k4 = sum(median(pilot[c + ("k4",)]) < median(pilot[c + ("k8",)]) for c in cells)
mentions(f"K = 4 had the lower median in {k4} of the {len(cells)} pilot cells")
drift = sum(abs(float(pr_v2[g, "pr", "stock", str(t)]["median_ms"]) - stock(g, "pr", t)) <=
            max(float(pr_v2[g, "pr", "stock", str(t)]["iqr_ms"]), float(gap[g, "pr", "stock", str(t)]["iqr_ms"]))
            for g in GRAPHS.values() for t in THREADS)
mentions(f"PageRank v2 re-ran stock GAP ({drift} of 16 medians within the larger IQR)")

# --- Table 3 and the Roofline paragraph: stock GAP profile at 8 threads.
_, hot = load("gap_v1_profile/hotspots.csv", "graph", "kernel")
_, counters = load("gap_v1_profile/counters.csv", "graph", "kernel")
roof = read_rows(RESULTS / "gap_v1_profile/roofline.csv")
_, karp = load("gap_v1_profile/karp_flatt.csv", "graph", "kernel", "threads")
SMALL, LARGE = ("gap_kron_65536", "gap_urand_65536"), ("gap_kron_262144", "gap_urand_262144")
HOT_LINE = {"pr": "pr.cc:49 contribution gather", "cc": "cc.cc:55 hooking root check",
            "tc": "tc.cc:55–61 row merge"}


def fspan(values, digits=0, suffix=""):
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return (low if low == high else f"{low}–{high}") + suffix


profile_expected = []
for name, k in KERNELS.items():
    rows = [hot[g, k] for g in SMALL + LARGE]
    lines = 2 if k == "tc" else 1
    samples = [float(r["top_line_pct"]) + (float(r["second_line_pct"]) if lines == 2 else 0) for r in rows]
    if k != "tc":
        check(f"{k} hot line", {r["top_line"].split(":")[0] + ":" + r["top_line"].split(":")[1] for r in rows},
              {HOT_LINE[k].split()[0]})
    miss = {g: float(counters[g, k]["cache_miss_pct"]) for g in SMALL + LARGE}
    profile_expected.append([
        name, HOT_LINE[k], fspan(samples, suffix="%"),
        fspan([float(r["openmp_runtime_pct"]) for r in rows], suffix="%"),
        fspan([float(counters[g, k]["ipc"]) for g in SMALL + LARGE], 2),
        fspan([miss[g] for g in SMALL]) + " → " + fspan([miss[g] for g in LARGE], suffix="%")])
check("Table 3 profile", report_table("| Kernel | Hot line | Samples | libgomp | IPC | Cache miss s16 → s18 |"),
      profile_expected)
small_roof = [r for r in roof if r["graph"] in SMALL]
large_roof = [r for r in roof if r["graph"] in LARGE]
mentions(f"{fspan([float(r['arithmetic_intensity']) for r in roof], 2)} flop/byte")
mentions(f"÷ {float(roof[0]['stream_triad_gbps']):.1f} GB/s STREAM triad")
mentions(f"DRAM roof of {fspan([float(r['dram_roof_gflops']) for r in roof], 1)} GFLOP/s")
mentions(f"its {fspan([float(r['working_set_mib']) for r in small_roof])} MiB working set")
mentions(f"GAP reaches {fspan([float(r['achieved_gflops']) for r in small_roof], 1)} GFLOP/s, above that roof")
mentions(f"({fspan([float(r['working_set_mib']) for r in large_roof])} MiB) it drops to "
         f"{fspan([float(r['achieved_gflops']) for r in large_roof], 1)}")
check("Roofline above DRAM roof at scale 16",
      all(float(r["achieved_gflops"]) > float(r["dram_roof_gflops"]) for r in small_roof), True)
mentions(f"Karp–Flatt serial fraction of "
         f"{fspan([float(karp[g, 'cc', '8']['karp_flatt_serial_fraction']) for g in SMALL], 2)} at 8 threads")
mentions(f"(other kernels at most "
         f"{max(float(karp[g, k, '8']['karp_flatt_serial_fraction']) for g in SMALL for k in ('pr', 'tc')):.2f})")

# --- Table 5 and the Amdahl paragraph: communication model, PMPI profile and Amdahl bound.
_, volume = load("gap_v1_model/volume.csv", "graph", "ranks")
PROFILE_CONFIGS = ("2x1", "4x1", "2x2", "4x2")


def mpi_profile(path):
    """Per-trial solve-phase bytes and mean-rank ms by call, setup waits, and mean solve/setup ms."""
    lines = path.read_text().splitlines()
    rows = [r for r in csv.DictReader(l for l in lines if not l.startswith("mpiprof,") and "," in l)
            if r.get("trial", "").isdigit()]
    trials, ranks = len(rows), int(rows[0]["workers"])
    calls, waits = {}, []
    for line in lines:
        if line.startswith("mpiprof,"):
            _, rank, phase, call, count, ms, nbytes = line.split(",")
            if phase == "solve" and not (call == "Reduce" and rows[0]["kernel"] != "tc"):
                entry = calls.setdefault(call, [0.0, 0.0])
                entry[0] += float(nbytes) / trials
                entry[1] += float(ms) / trials / ranks
            if phase == "setup" and call == "Bcast" and rank != "0":
                waits.append(float(ms) / trials)
    mean = lambda field: sum(float(r[field]) for r in rows) / trials
    return rows, calls, waits, mean("solve_ms"), mean("setup_ms")


def model_bytes(graph, kernel, ranks, iterations):
    m = volume[graph, str(ranks)]
    if kernel == "pr":
        return iterations * int(m["pr_bytes_per_iteration"])
    if kernel == "cc":
        return int(m["cc_subscribe_bytes"]) + int(m["cc_update_bytes_total"])
    return int(m["tc_request_bytes"]) + int(m["tc_reply_bytes"])


def span_text(values, digits=0, suffix=""):
    values = [f"{v:.{digits}f}" for v in values]
    low, high = min(values, key=float), max(values, key=float)
    return (low if low == high else f"{low}–{high}") + suffix


shares, solve_mb, waits_all, exact = {}, {}, [], 0
for g in GRAPHS.values():
    for k in KERNELS.values():
        for config in PROFILE_CONFIGS:
            ranks = int(config[0])
            rows, calls, waits, solve_ms, setup_ms = mpi_profile(RESULTS / f"gap_v1_mpi_profile/raw/{k}_{g}_{config}.txt")
            check(f"MPI profile trials {k} {g} {config}", len(rows), 8)
            measured = calls["Allgatherv" if k == "pr" else "Alltoallv"][0]
            predicted = model_bytes(g, k, ranks, int(rows[0]["iterations"]))
            exact += measured == predicted
            if k == "cc":
                # graphbench's own label-payload count agrees with the model too.
                check(f"CC label payload {g} {config}", rows[0]["label_payload_ints"],
                      volume[g, str(ranks)]["cc_label_payload_ints"])
            shares[k, g, config] = 100 * sum(ms for _, ms in calls.values()) / solve_ms
            solve_mb[k, g, ranks] = predicted / 1e6
            if k != "pr":
                waits_all.append(100 * sum(waits) / len(waits) / setup_ms)
check("Modelled bytes equal measured bytes", exact, 48)
S16 = ("gap_kron_65536", "gap_urand_65536")
CALL = {"pr": "Allgatherv", "cc": "Alltoall counts (wait)", "tc": "Alltoall counts (wait)"}
check("Table 5 model and MPI profile",
      report_table("| Kernel | MB per solve s16, R = 2 → 4 | MPI share 4×1 | MPI share 4×2 | Largest solve call |"),
      [[name, span_text([solve_mb[k, g, 2] for g in S16], 1) + " → " + span_text([solve_mb[k, g, 4] for g in S16], 1),
        span_text([shares[k, g, "4x1"] for g in GRAPHS.values()], suffix="%"),
        span_text([shares[k, g, "4x2"] for g in GRAPHS.values()], suffix="%"), CALL[k]]
       for name, k in KERNELS.items()])
growth = {k: span_text([solve_mb[k, g, 4] / solve_mb[k, g, 2] for g in GRAPHS.values()], 1) for k in KERNELS.values()}
mentions(f"From R = 2 to 4 bytes grow {growth['pr']}×, {growth['cc']}× and {growth['tc']}×")
mentions("measured exactly these bytes in all 48 runs")
kron_s = [int(volume[g, r]["cc_subscriptions"]) / int(volume[g, r]["vertices"])
          for g in GRAPHS.values() if "kron" in g for r in ("2", "4")]
mentions(f"({min(kron_s):.2f}n–{max(kron_s):.1f}n on Kron)")
check("Urand subscriptions are n(R - 1) within 0.1%",
      all(abs(int(volume[g, r]["cc_subscriptions"]) / (int(volume[g, r]["vertices"]) * (int(r) - 1)) - 1) < 1e-3
          for g in GRAPHS.values() if "urand" in g for r in ("2", "4")), True)
mentions("with S ≈ n(R − 1) remote row entries on Urand")
mentions(f"first broadcast for {span_text(waits_all)}% of Components and Triangles setup")
# Amdahl, recomputed from the archived phase and hybrid summaries.
bound = lambda f, p: 1 / (f + (1 - f) / p)
amdahl_points = []
for g in GRAPHS.values():
    for k in KERNELS.values():
        one = phase[g, k, "1"]
        f = float(one["setup_median_ms"]) / float(one["median_ms"])
        for r, t in ((2, 1), (4, 1), (1, 2), (2, 2), (4, 2), (2, 4)):
            total = float(phase[g, k, str(r)]["median_ms"]) if t == 1 else float(hybrid[g, k, str(r), str(t)]["total_median_ms"])
            amdahl_points.append((g, k, r, t, f, float(one["median_ms"]) / total, bound(f, r * t)))
check("No multi-rank point exceeds its Amdahl bound",
      [p[:4] for p in amdahl_points if p[2] > 1 and round(p[5], 2) > round(p[6], 2)], [])
cc_f = [p[4] for p in amdahl_points if p[1] == "cc"]
mentions(f"Components (f = {min(cc_f):.2f}–{max(cc_f):.2f}) can never pass 1/f = "
         f"{1 / max(cc_f):.2f}–{1 / min(cc_f):.2f}× and reached "
         + span_text([round(p[5], 2) for p in amdahl_points if p[1] == "cc" and p[2] * p[3] == 8 and p[2] > 1], 2)
         + "× at 8 workers")
reach = lambda k: span_text([100 * round(p[5], 2) / round(p[6], 2) for p in amdahl_points
                             if p[1] == k and p[2] * p[3] == 8 and p[2] > 1])
mentions(f"Triangles reached {reach('tc')}% of its 8-worker bound, PageRank only {reach('pr')}%")

# --- Table 6: equal cores.
check("Table 6 equal cores",
      report_table("| Kernel | Graph | 4×1 | 2×2 | 4×1 ÷ 2×2 | 2×1 | 1×2 | 2×1 ÷ 1×2 |"),
      [[name, label, f"{r1(g, k, 4):.3f}", f"{hyb(g, k, 2, 2):.3f}", ratio(r1(g, k, 4) / hyb(g, k, 2, 2)),
        f"{r1(g, k, 2):.3f}", f"{hyb(g, k, 1, 2):.3f}", ratio(r1(g, k, 2) / hyb(g, k, 1, 2))]
       for name, k in KERNELS.items() for label, g in GRAPHS.items()])
for name, k in KERNELS.items():
    mentions(span([r1(g, k, 4) / hyb(g, k, 2, 2) for g in GRAPHS.values()]))

# --- Table 7: the R x T sweep against stock GAP.
sweep_expected = []
for name, k in KERNELS.items():
    for label, g in GRAPHS.items():
        cells = []
        for r, t in SWEEP:
            cell = ratio(stock(g, k, r * t) / solve(g, k, r, t))
            cells.append(f"**{cell}**" if (r, t) == (4, 2) else cell)
        sweep_expected.append([name, label, *cells])
check("Table 7 sweep vs GAP",
      report_table("| Kernel | Graph | " + " | ".join(f"{r}×{t}" for r, t in SWEEP) + " |"), sweep_expected)
hybrid_wins = sum(stock(g, k, r * t) > hyb(g, k, r, t)
                  for g in GRAPHS.values() for k in KERNELS.values() for r, t in HYBRID_CONFIGS)
r1_wins = sum(stock(g, k, r) > r1(g, k, r) for g in GRAPHS.values() for k in KERNELS.values() for r in (1, 2, 4))
mentions(f"One-thread points beat stock GAP in {r1_wins} of 36 cases, hybrids in {hybrid_wins} of 48")
mentions(span([stock(g, k, 8) / hyb(g, k, 4, 2) for g in GRAPHS.values() for k in KERNELS.values()]))

# --- Table 8: stock GAP at 8 threads against our 4 x 2 hybrid, scale 16, in milliseconds.
check("Table 8 hybrid vs GAP",
      report_table("| Kernel | Graph | GAP 8T ms | Ours 4×2 solve ms | Ours 4×2 total ms | GAP ÷ solve | GAP ÷ total |"),
      [[name, label, f"{stock(g, k, 8):.2f}", f"{hyb(g, k, 4, 2):.2f}", f"{hyb(g, k, 4, 2, 'total_median_ms'):.2f}",
        ratio(stock(g, k, 8) / hyb(g, k, 4, 2)), f"{stock(g, k, 8) / hyb(g, k, 4, 2, 'total_median_ms'):.3f}×"]
       for name, k in KERNELS.items() for label, g in GRAPHS.items() if label.endswith("16")])
same_ranks = sum(r1(g, k, r) > hyb(g, k, r, t)
                 for g in GRAPHS.values() for k in KERNELS.values() for r, t in HYBRID_CONFIGS)
mentions(f"in {same_ranks} of 48 configurations")

# 2 x 4 against 4 x 2.
fewer = {k: sum(hyb(g, k, 2, 4) < hyb(g, k, 4, 2) for g in GRAPHS.values()) for k in KERNELS.values()}
mentions(f"for PageRank on {fewer['pr']} of 4 graphs and Triangles on {fewer['tc']} of 4, "
         f"but for Components on {fewer['cc']} of 4")

# --- Table 9: parallel efficiency, S = stock GAP 1T / time, P = total workers.
efficiency = []
for name, k in KERNELS.items():
    one = {g: stock(g, k, 1) for g in GRAPHS.values()}
    cells = [pct_span([one[g] / (8 * stock(g, k, 8)) for g in GRAPHS.values()]),
             pct_span([one[g] / (4 * r1(g, k, 4)) for g in GRAPHS.values()])]
    cells += [pct_span([one[g] / (r * t * hyb(g, k, r, t)) for g in GRAPHS.values()])
              for r, t in HYBRID_CONFIGS]
    efficiency.append([name, *cells])
check("Table 9 efficiency", report_table("| Kernel | GAP 8T | 4×1 | 1×2 | 2×2 | 4×2 | 2×4 |"), efficiency)

# --- Table 10: patched GAP against stock GAP.
labels = {g: label for label, g in GRAPHS.items()}
patch_expected = []
for label, kernel, session, speedups in (
        ("PageRank v1", "pr", "archived", v1),
        ("PageRank v2", "pr", "same-session stock", v2),
        ("Components", "cc", "archived",
         {(g, t): stock(g, "cc", t) / float(gap[g, "cc", "patched", str(t)]["median_ms"])
          for g in GRAPHS.values() for t in THREADS}),
        ("Triangles", "tc", "archived",
         {(g, t): stock(g, "tc", t) / float(gap[g, "tc", "patched", str(t)]["median_ms"])
          for g in GRAPHS.values() for t in THREADS})):
    worst = min(speedups, key=speedups.get)
    patch_expected.append([label, session, f"{geomean(speedups.values()):.3f}",
                           f"{ratio(speedups[worst])} ({labels[worst[0]]} {worst[1]}T)",
                           f"{sum(x > 1 for x in speedups.values())} of 16",
                           f"{sum(x < 0.90 for x in speedups.values())} of 16"])
check("Table 10 patched GAP", report_table("| Patch | Stock run | Geomean | Worst | Faster | Below 0.90× |"),
      patch_expected)

# --- Table 11: scale-18 check, solve-time ratios beside scale 16.
big_rows, big = load("gap_v1_scale18/summary.csv", "graph", "kernel", "ranks", "threads")
_, big_inputs = load("gap_v1_scale18/inputs.csv", "graph")
big_checks, _ = load("gap_v1_scale18/verification.csv", "graph", "kernel", "mode")
check("Scale-18 configurations", len(big_rows), 36)
check("Scale-18 verification", [r["verified"] for r in big_checks], ["PASS"] * 18)
big_trials = read_rows(RESULTS / "gap_v1_scale18/trials.csv")
check("Scale-18 trial count", len(big_trials), 36 * 16)
big_groups = {}
for row in big_trials:
    big_groups.setdefault((row["graph"], row["kernel"], row["ranks"], row["threads"]), []).append(row)
for key, group in big_groups.items():
    for phase_name in ("total",) if key[2] == "1" else ("total", "setup", "solve"):
        times = sorted(float(row[f"{phase_name}_ms"]) for row in group)
        check(f"Scale-18 {phase_name} median {key}", f"{median(times):.6f}",
              big[key][f"{phase_name}_median_ms"])


def big_solve(graph, kernel, ranks, threads):
    return float(big[graph, kernel, str(ranks), str(threads)]["solve_median_ms"])


def big_gap(graph, kernel, threads):
    return float(big[graph, kernel, "1", str(threads)]["total_median_ms"])


scale18_expected = []
for name, k in KERNELS.items():
    for family in ("Kron", "Urand"):
        g16, g18 = f"gap_{family.lower()}_65536", f"gap_{family.lower()}_262144"
        scale18_expected.append([name, family, ratio(r1(g16, k, 4) / hyb(g16, k, 2, 2)),
                                 ratio(big_solve(g18, k, 4, 1) / big_solve(g18, k, 2, 2)),
                                 ratio(stock(g16, k, 8) / hyb(g16, k, 4, 2)),
                                 ratio(big_gap(g18, k, 8) / big_solve(g18, k, 4, 2))])
check("Table 11 scale 18",
      report_table("| Kernel | Graph | 4×1 ÷ 2×2, s16 | 4×1 ÷ 2×2, s18 | GAP 8T ÷ 4×2, s16 | GAP 8T ÷ 4×2, s18 |"),
      scale18_expected)
for g in ("gap_kron_262144", "gap_urand_262144"):
    row = big_inputs[g,]
    mentions(f"{int(row['vertices']):,}")
    mentions(f"{int(row['arcs']) / 1e6:.2f}M")
mentions(f"2×2 now beats GAP at 4 threads on Kron 18 "
         f"({ratio(big_gap('gap_kron_262144', 'pr', 4) / big_solve('gap_kron_262144', 'pr', 2, 2))})")
mentions("Components setup is " + pct_span([float(r["setup_median_ms"]) / float(r["total_median_ms"])
                                            for r in big_rows if r["kernel"] == "cc" and r["mode"] != "stock"]))

# --- Correctness counts.
check("GAP study configurations", len(gap_rows), 148)
check("Hybrid verification", [r["verified"] for r in hybrid_checks.values()], ["PASS"] * 48)
check("PageRank v2 verification", [r["verified"] for r in pr_v2_checks.values()], ["PASS"] * 48)
check("CC stability", [r["verified"] for r in stability.values()], ["PASS"] * 4)
solves = sum(int(r["verified_solves"]) for r in stability.values())
mentions(f"{solves // 4} verified solves per graph ({solves} in total)")

if failures:
    print("FAILED", *failures, sep="\n")
    sys.exit(1)
print("PASS: Tables 1-11 of REPORT.md match the CSVs "
      "(inputs, PageRank v1/v2, stock GAP profile, cost model and MPI profile, equal cores, R×T sweep, hybrid against GAP, efficiency, patch summary, scale 18).")
print(f"PASS: {len(trials)} hybrid trials reproduce the hybrid summary; "
      f"{len(raw)} R×1 trials reproduce the phase summary, comparison, best and sanity CSVs; "
      f"{len(big_trials)} scale-18 trials reproduce the scale-18 summary.")
print(f"PASS: modelled bytes equal PMPI-measured bytes in all {exact} profiled runs; "
      "no multi-rank point exceeds its Amdahl bound.")
print(f"PASS: 148 GAP study, 48 hybrid, 48 PageRank v2 and 18 scale-18 configurations verified; "
      f"{solves} CC hybrid stability solves.")
