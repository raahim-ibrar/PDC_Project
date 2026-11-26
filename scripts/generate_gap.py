"""Generate reproducible, scaled-down versions of GAP's Kron and Urand inputs."""

import argparse
from pathlib import Path
from random import Random


def generate(scale, kron):
    vertex_count = 1 << scale
    rng = Random(2026 + scale)
    labels = list(range(vertex_count))
    if kron:
        rng.shuffle(labels)
    edges = set()
    for _ in range(16 * vertex_count):
        if kron:
            source = destination = 0
            for _ in range(scale):
                quadrant = rng.random()
                source = (source << 1) | (quadrant >= 0.76)
                destination = (destination << 1) | (0.57 <= quadrant < 0.76 or quadrant >= 0.95)
            source, destination = labels[source], labels[destination]
        else:
            source, destination = rng.randrange(vertex_count), rng.randrange(vertex_count)
        if source != destination:
            edges.add((source, destination))
            edges.add((destination, source))
    return vertex_count, edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for scale in (12, 14):
        for name in ("kron", "urand"):
            vertices, edges = generate(scale, name == "kron")
            path = args.data_dir / f"{name}_{vertices}.txt"
            with path.open("w", encoding="ascii", newline="\n") as output:
                output.write(f"{vertices} {len(edges)}\n")
                output.writelines(f"{source} {destination}\n" for source, destination in sorted(edges))
            print(f"{path.name}: {vertices:,} vertices, {len(edges):,} directed CSR entries")


if __name__ == "__main__":
    main()
