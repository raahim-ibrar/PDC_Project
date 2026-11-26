#!/bin/sh
set -eu
unset DOCKER_HOST DOCKER_CONTEXT

# Run from the Linux directory that contains cluster/, data/ and gap-reference/.
expected=941462c7c42e786e4e006a9211b0576ef78d23f7
actual=$(git -C gap-reference/gapbs rev-parse HEAD)
if [ "$actual" != "$expected" ]; then
    echo "Expected GAP source at $expected, found $actual." >&2
    exit 1
fi

compose() {
    docker compose -f cluster/compose.yaml "$@"
}

compose up -d --no-build --pull never --wait node1
trap 'compose stop node1' EXIT
compose exec -T node1 mkdir -p /tmp/noxans-gapbs /tmp/noxans-gap-source
# Build from the committed archive, independent of Windows checkout line endings.
git -C gap-reference/gapbs archive --output=/tmp/noxans-gap-reference.tar "$expected"
compose exec -T node1 tar -xf - -C /tmp/noxans-gapbs < /tmp/noxans-gap-reference.tar
compose cp gap-reference/noxans/. node1:/tmp/noxans-gap-source
compose exec -T node1 make -B -C /tmp/noxans-gapbs -j2 'CXX_FLAGS=-std=c++11 -O3 -march=native -fopenmp' converter pr_spmv cc_sv tc
compose exec -T node1 cmake -S /tmp/noxans-gap-source -B /tmp/noxans-gap-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native
compose exec -T node1 cmake --build /tmp/noxans-gap-build --parallel 2
python3 gap-reference/scripts/benchmark_gap.py --results results/gap_reference
