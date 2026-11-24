from pathlib import Path
from random import Random

data = Path(__file__).resolve().parents[1] / "data"


def write_graph(path, n, neighbours, labels):
    with path.open("w", encoding="ascii") as file:
        file.write(f"{n} {n * 8}\n")
        for source, destinations in enumerate(neighbours):
            for destination in destinations:
                file.write(f"{labels[source]} {labels[destination]}\n")


for n in (10_000, 100_000):
    rng = Random(2026 + n)
    vertices = range(n)
    hub_count = n // 100
    uniform = [rng.sample(vertices, 8) for _ in vertices]
    clustered = [
        rng.sample(range(hub_count), 6) + rng.sample(range(hub_count, n), 2)
        for _ in vertices
    ]
    shuffled = list(vertices)
    rng.shuffle(shuffled)
    write_graph(data / f"uniform_{n}.txt", n, uniform, vertices)
    write_graph(data / f"clustered_{n}.txt", n, clustered, vertices)
    write_graph(data / f"shuffled_{n}.txt", n, clustered, shuffled)
