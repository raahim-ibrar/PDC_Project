#!/bin/sh
set -eu
unset DOCKER_HOST DOCKER_CONTEXT

# Run from the Linux workspace containing cluster/, data/, and the prior manifests.
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
revision=e767504cd438e4e9fb53adc892af5d156556df22
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 GAP_V1_GITHUB_ARCHIVE [--verify-only | --mpi-only] [--kernels pr,cc,tc] [--no-mpi] [--results DIRECTORY]" >&2
    exit 2
fi
archive=$1
shift
mpi_only=false
for argument do
    if [ "$argument" = "--mpi-only" ]; then mpi_only=true; fi
done
# GitHub's commit archive names its root after the full source revision.
archive_root=$(tar -tzf "$archive" | sed -n '1p')
if [ "$archive_root" != "gapbs-$revision/" ]; then
    echo "Expected a GitHub source archive for GAP commit $revision." >&2
    exit 1
fi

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
stage=$(node mktemp -d /tmp/noxans-gap-v1.XXXXXX)
case "$stage" in
    /tmp/noxans-gap-v1.??????) ;;
    *) stage=; exit 1 ;;
esac
node chmod 755 "$stage"
node mkdir -p "$stage/noxans"
if [ "$mpi_only" = false ]; then
    node mkdir -p "$stage/stock" "$stage/patched"
    node tar -xzf - --strip-components=1 -C "$stage/stock" < "$archive"
    node cp -a "$stage/stock/." "$stage/patched"
    node patch -d "$stage/patched" -p1 < "$repo/experiments/gap_v1/kernels.patch"
    for variant in stock patched; do
        node make -C "$stage/$variant" -j2 \
            'CXX_FLAGS=-std=c++11 -O3 -march=native -fopenmp' pr cc tc
    done
    node g++ -std=c++11 -O3 -march=native -fopenmp -DGAP_EQUAL_VERTEX_RANGES \
        "$stage/patched/src/pr.cc" -o "$stage/patched/pr_equal"
fi

compose cp "$repo/PDC_Project/." "node1:$stage/noxans"
node mpicxx -std=c++20 -O3 -march=native -fopenmp \
    "$stage/noxans/graphbench.cpp" -o "$stage/graphbench"
mpi_copy=$(mktemp "$PWD/.gap-v1-graphbench.XXXXXX")
compose cp "node1:$stage/graphbench" "$mpi_copy"
for worker in node2 node3 node4; do
    compose exec -T "$worker" mkdir -m 755 "$stage"
    compose cp "$mpi_copy" "$worker:$stage/graphbench"
    compose exec -T "$worker" chmod 755 "$stage/graphbench"
done
compose exec -T -u mpi node1 /opt/noxans/run-mpi 4
python3 "$repo/scripts/benchmark_gap_v1.py" "$stage" "$@"
