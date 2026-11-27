#!/bin/sh
set -eu
unset DOCKER_HOST DOCKER_CONTEXT

# Run from the same Linux directory as the official GAP comparison.
revision=941462c7c42e786e4e006a9211b0576ef78d23f7
archive=/tmp/noxans-gap-cc.tar
source=/tmp/noxans-gap-cc
git -C gap-reference/gapbs archive --output="$archive" "$revision"

compose() { docker compose -f cluster/compose.yaml "$@"; }
compose up -d --no-build --pull never --wait node1
trap 'compose stop node1' EXIT
compose exec -T node1 mkdir -p "$source"
compose exec -T node1 tar -xf - -C "$source" < "$archive"
compose exec -T node1 g++ -std=c++11 -O3 -march=native -fopenmp "$source/src/cc_sv.cc" -o "$source/cc_sv"
if [ "${1:-}" = "--static-control" ]; then
    # Derive the control from the same baseline with only its schedule changed.
    compose exec -T node1 sh -c 'sed "s/schedule(dynamic, 16384)/schedule(static)/" "$1/src/cc_sv.cc" > "$1/src/cc_sv_static.cc"' sh "$source"
    compose exec -T node1 g++ -std=c++11 -O3 -march=native -fopenmp "$source/src/cc_sv_static.cc" -o "$source/cc_sv_static"
fi
compose exec -T node1 patch -d "$source" -p1 < gap-reference/edge_balanced.patch
compose exec -T node1 g++ -std=c++11 -O3 -march=native -fopenmp "$source/src/cc_sv.cc" -o "$source/cc_sv_balanced"
python3 gap-reference/scripts/benchmark_gap_cc.py "$@"
