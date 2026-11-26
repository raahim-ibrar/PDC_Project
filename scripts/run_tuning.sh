#!/bin/sh
set -eu

# Run inside Noxans-MPI from /mnt/d/Noxans-MPI.
unset DOCKER_HOST DOCKER_CONTEXT
compose() {
    docker compose -f cluster/compose.yaml "$@"
}

compose up -d --no-build --pull never --wait
compose exec -T node1 mkdir -p /tmp/noxans-tuning-source
compose cp syllabus/PDC_Project/. node1:/tmp/noxans-tuning-source
compose exec -T node1 mpicxx -std=c++20 -O3 -march=native -fopenmp \
    -fopt-info-vec-optimized=/tmp/noxans-tuning.vec \
    /tmp/noxans-tuning-source/graphbench.cpp -o /tmp/noxans-tuning-graphbench
compose cp node1:/tmp/noxans-tuning-graphbench syllabus/graphbench
compose cp node1:/tmp/noxans-tuning.vec syllabus/vectorization.txt
for worker in node2 node3 node4; do
    compose cp syllabus/graphbench "$worker":/tmp/noxans-tuning-graphbench
    compose exec -T "$worker" chmod 755 /tmp/noxans-tuning-graphbench
done
if [ "$#" -gt 0 ]; then
    python3 - <<'PY'
from pathlib import Path

n = 2048
path = Path("data/path_2048.txt")
with path.open("w", encoding="ascii") as output:
    output.write(f"{n} {n - 1}\n")
    output.writelines(f"{i + 1} {i}\n" for i in range(n - 1))
PY
    python3 syllabus/scripts/tune_cluster.py "$@"
    exit
fi
python3 syllabus/scripts/tune_cluster.py --verify --results results/syllabus/four
python3 syllabus/scripts/tune_cluster.py --workers 2 --graphs kron_16384 urand_16384 \
    --results results/syllabus/two
