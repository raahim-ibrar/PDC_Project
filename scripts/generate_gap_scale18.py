"""Generate the scale-18 Kron and Urand inputs with the same pipeline as the study inputs.

Run from the Linux workspace (cluster/, data/) with GAP's converter at commit 941462c
built in node1 at /tmp/noxans-gapbs. Writes paired data/<name>.el and .txt files
(isolates removed) and records them in a separate manifest, so the existing
results/gap_reference/inputs.csv is left unchanged.
"""

import argparse
from pathlib import Path

from benchmark_gap import generate
from tune_cluster import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=18)
    args = parser.parse_args()
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for family in ("kron", "urand"):
        rows.append(generate(family, args.scale))
        print(rows[-1], flush=True)
    write_csv(args.manifest, rows)


if __name__ == "__main__":
    main()
