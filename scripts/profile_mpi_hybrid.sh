#!/bin/sh
# Profile our MPI and hybrid backends with the PMPI profiler (scripts/mpi_profile.cpp).
#
# Usage, from the Linux workspace containing cluster/ and data/:
#   sh /path/to/checkout/scripts/profile_mpi_hybrid.sh [OUTPUT_DIR] [TRIALS]
#
# Builds graphbench and the profiler from this checkout into a temporary stage on all
# four nodes (the cluster image is unchanged), then runs each kernel at R x T =
# 2x1, 4x1 (pure MPI backends) and 2x2, 4x2 (hybrid backends) on the four main inputs.
# Each launch runs one verified warm-up plus TRIALS verified trials; graphbench's CSV
# goes to stdout and the profiler's per-rank counters to the same file.
set -eu
unset DOCKER_HOST DOCKER_CONTEXT
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out=${1:-results/gap_v1_mpi_profile/raw}
trials=${2:-8}
mkdir -p "$out"
out=$(CDPATH= cd -- "$out" && pwd)
compose() { docker compose -f cluster/compose.yaml "$@"; }
node() { compose exec -T node1 "$@"; }
stage=
copy=
cleanup() {
    if [ -n "$stage" ]; then
        for worker in node1 node2 node3 node4; do
            compose exec -T "$worker" rm -rf -- "$stage" || true
        done
    fi
    [ -z "$copy" ] || rm -rf -- "$copy"
    compose stop
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
compose up -d --no-build --pull never --wait
stage=$(node mktemp -d /tmp/noxans-mpiprof.XXXXXX)
case "$stage" in
    /tmp/noxans-mpiprof.??????) ;;
    *) stage=; exit 1 ;;
esac
node chmod 755 "$stage"
node mkdir -p "$stage/noxans"
compose cp "$repo/PDC_Project/." "node1:$stage/noxans"
compose cp "$repo/scripts/mpi_profile.cpp" "node1:$stage/mpi_profile.cpp"
node mpicxx -std=c++20 -O3 -march=native -fopenmp "$stage/noxans/graphbench.cpp" -o "$stage/graphbench"
node mpicxx -std=c++20 -O2 -shared -fPIC "$stage/mpi_profile.cpp" -o "$stage/libmpiprofile.so"
copy=$(mktemp -d "$PWD/.mpiprof.XXXXXX")
compose cp "node1:$stage/graphbench" "$copy/graphbench"
compose cp "node1:$stage/libmpiprofile.so" "$copy/libmpiprofile.so"
for worker in node2 node3 node4; do
    compose exec -T "$worker" mkdir -m 755 "$stage"
    compose cp "$copy/graphbench" "$worker:$stage/graphbench"
    compose cp "$copy/libmpiprofile.so" "$worker:$stage/libmpiprofile.so"
done
for worker in node1 node2 node3 node4; do
    compose exec -T "$worker" chmod 755 "$stage" "$stage/graphbench" "$stage/libmpiprofile.so"
done

for g in gap_kron_16384 gap_urand_16384 gap_kron_65536 gap_urand_65536; do
    for k in pr cc tc; do
        for rt in 2x1 4x1 2x2 4x2; do
            r=${rt%x*}; t=${rt#*x}
            if [ "$t" = 1 ]; then
                case $k in pr) b=mpi-fused;; cc) b=mpi-sparse;; tc) b=mpi-adaptive;; esac
            else
                case $k in pr) b=mpi-fused-hybrid;; cc) b=mpi-sparse-hybrid;; tc) b=mpi-adaptive-hybrid;; esac
            fi
            extra=; [ "$k" = pr ] && extra=1e-4
            compose exec -T -u mpi node1 /opt/noxans/run-mpi "$r" env LD_PRELOAD="$stage/libmpiprofile.so" \
                OMP_NUM_THREADS="$t" OMP_DYNAMIC=FALSE OMP_PROC_BIND=false \
                "$stage/graphbench" "$k" "/data/$g.txt" "$b" "$r" "$trials" $extra \
                > "$out/${k}_${g}_${rt}.txt" 2>&1
            echo "profiled $k $g $rt"
        done
    done
done
