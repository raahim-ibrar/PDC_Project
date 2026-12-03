#!/bin/sh
set -eu
unset DOCKER_HOST DOCKER_CONTEXT

# Run from the Linux workspace containing cluster/, data/, and results/gap_reference/.
# Builds graphbench from this checkout into a temporary stage on all four nodes,
# so the installed cluster image is left unchanged.
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
compose() { docker compose -f cluster/compose.yaml "$@"; }
node() { compose exec -T node1 "$@"; }
stage=
mpi_copy=
cleanup() {
    if [ -n "$stage" ]; then
        for worker in node1 node2 node3 node4; do
            compose exec -T "$worker" rm -rf -- "$stage" || true
        done
    fi
    if [ -n "$mpi_copy" ]; then
        rm -f -- "$mpi_copy"
    fi
    compose stop
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
compose up -d --no-build --pull never --wait
stage=$(node mktemp -d /tmp/noxans-hybrid.XXXXXX)
case "$stage" in
    /tmp/noxans-hybrid.??????) ;;
    *) stage=; exit 1 ;;
esac
node chmod 755 "$stage"
node mkdir -p "$stage/noxans"
compose cp "$repo/PDC_Project/." "node1:$stage/noxans"
node mpicxx -std=c++20 -O3 -march=native -fopenmp \
    "$stage/noxans/graphbench.cpp" -o "$stage/graphbench"
mpi_copy=$(mktemp "$PWD/.gap-v1-hybrid-graphbench.XXXXXX")
compose cp "node1:$stage/graphbench" "$mpi_copy"
for worker in node2 node3 node4; do
    compose exec -T "$worker" mkdir -m 755 "$stage"
    compose cp "$mpi_copy" "$worker:$stage/graphbench"
    compose exec -T "$worker" chmod 755 "$stage/graphbench"
done
node chmod 755 "$stage/graphbench"
compose exec -T -u mpi node1 /opt/noxans/run-mpi 4
python3 "$repo/scripts/benchmark_gap_v1_hybrid.py" "$stage/graphbench" "$@"
