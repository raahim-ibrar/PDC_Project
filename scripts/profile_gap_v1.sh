#!/bin/sh
# Profile stock GAP v1.0 (pr, cc, tc) with Linux perf and measure memory bandwidth.
#
# Usage, from the Linux workspace containing data/ (the checksum-verified inputs):
#   sh scripts/profile_gap_v1.sh GAP_V1_GITHUB_ARCHIVE [OUTPUT_DIR]
#
# Runs in a throwaway privileged container from the cluster image, so perf can read
# hardware counters without changing the host or the image. perf (linux-tools) is
# installed inside that container only. Stock GAP is built with the study's flags plus
# -g (symbols only; no change to optimization).
set -eu
unset DOCKER_HOST DOCKER_CONTEXT
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
archive=$(CDPATH= cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")
out=${2:-results/gap_v1_profile/raw}
mkdir -p "$out"
out=$(CDPATH= cd -- "$out" && pwd)

docker run --rm --privileged --entrypoint sh \
    -v "$PWD/data:/data:ro" -v "$archive:/gap.tar.gz:ro" -v "$repo/scripts:/scripts:ro" -v "$out:/out" \
    noxans-mpi:local -c '
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update >/dev/null && apt-get install -y linux-tools-generic >/dev/null
perf=$(ls /usr/lib/linux-tools/*/perf | head -1)
$perf --version > /out/perf_version.txt
lscpu > /out/lscpu.txt
mkdir -p /gap && tar -xzf /gap.tar.gz --strip-components=1 -C /gap
make -C /gap -j8 "CXX_FLAGS=-std=c++11 -O3 -march=native -fopenmp -g" pr cc tc >/dev/null
g++ -O3 -march=native -fopenmp /scripts/stream_triad.cpp -o /stream
for t in 1 4 8 16; do OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores /stream; done > /out/stream.csv

events=task-clock,cycles,instructions,cache-references,cache-misses,branches,branch-misses
omp="env OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close"
for g in gap_kron_65536 gap_urand_65536 gap_kron_262144 gap_urand_262144; do
    for k in pr cc tc; do
        # Trials sized so the kernel dominates the n-trial run.
        case $k in pr) n=400;; cc) n=1000;; tc) n=40;; esac
        case $g in *262144) n=$((n / 4));; esac
        extra=; [ "$k" = pr ] && extra="-i 1000 -t 1e-4"
        # Counters for 1 trial and for n trials: the difference isolates the kernel
        # from reading and building the graph.
        for trials in 1 $n; do
            $perf stat -x, -e $events -o /out/stat_${k}_${g}_n${trials}.csv -- \
                $omp /gap/$k -s -f /data/$g.el -n $trials -a $extra > /out/gap_${k}_${g}_n${trials}.txt 2>&1
        done
        # Sampled hotspots over the n-trial run, by function and by source line.
        $perf record -q -F 1999 -o /tmp/p.data -- $omp /gap/$k -s -f /data/$g.el -n $n -a $extra >/dev/null 2>&1
        $perf report -q -i /tmp/p.data --stdio --no-children --sort symbol --percent-limit 0.5 \
            > /out/hot_symbol_${k}_${g}.txt 2>/dev/null
        $perf report -q -i /tmp/p.data --stdio --no-children --sort srcline --percent-limit 1 \
            > /out/hot_line_${k}_${g}.txt 2>/dev/null
        echo "profiled $k $g ($n trials)"
    done
done
'
