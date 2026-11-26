"""Build the four additional benchmark inputs in the project's edge-list format."""

import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from generate_gap import generate

SNAP = "https://snap.stanford.edu/data/p2p-Gnutella31.txt.gz"


def gnutella():
    with urlopen(SNAP, timeout=60) as source:
        snapshot = source.read()
    edges = {
        tuple(map(int, line.split()))
        for line in gzip.decompress(snapshot).splitlines()
        if line.strip() and not line.startswith(b"#")
    }
    ids = sorted({vertex for edge in edges for vertex in edge})
    if (len(ids), len(edges)) != (62586, 147892):
        raise ValueError("SNAP graph differs from the published vertex or edge count.")
    remap = {vertex: index for index, vertex in enumerate(ids)}
    return len(ids), sorted((remap[u], remap[v]) for u, v in edges), sha256(snapshot).hexdigest()


def grid(width):
    for row in range(width):
        for column in range(width):
            v = row * width + column
            if column + 1 < width:
                yield v, v + 1
                yield v + 1, v
            if row + 1 < width:
                yield v, v + width
                yield v + width, v


def write_graph(directory, name, vertices, edges, source, source_hash=""):
    path = directory / f"{name}.txt"
    with path.open("w", encoding="ascii", newline="\n") as output:
        output.write(f"{vertices} {len(edges)}\n")
        output.writelines(f"{u} {v}\n" for u, v in edges)
    with path.open("rb") as data:
        digest = sha256(data.read()).hexdigest()
    print(f"{name}: {vertices:,} vertices, {len(edges):,} input arcs", flush=True)
    return dict(graph=name, vertices=vertices, input_arcs=len(edges), source=source,
                source_sha256=source_hash, graph_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    metadata = []
    n, edges, digest = gnutella()
    metadata.append(write_graph(args.data_dir, "gnutella31", n, edges, SNAP, digest))
    metadata.append(write_graph(args.data_dir, "grid_256", 256**2, sorted(grid(256)),
                                "Undirected 256 by 256 grid"))
    for family in ("kron", "urand"):
        n, arcs = generate(16, family == "kron")
        metadata.append(write_graph(args.data_dir, f"{family}_{n}", n, sorted(arcs),
                                    f"GAP {family} family, scale 16, seed 2042"))
    with (args.data_dir / "extended_inputs.csv").open("w", encoding="ascii", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(metadata[0]))
        writer.writeheader()
        writer.writerows(metadata)


if __name__ == "__main__":
    main()
