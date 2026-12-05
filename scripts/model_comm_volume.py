"""Communication-volume model for the MPI and hybrid backends (run from the repository root).

Usage: python3 scripts/model_comm_volume.py DATA_DIR

For each main input and R = 2 and 4 ranks it counts, from the graph alone, the bytes that
the code in PDC_Project/distributed.hpp moves between ranks (bytes received from other
ranks, summed over ranks). Rows are split into R equal vertex blocks, as in distribute().

  PageRank (mpi-fused, mpi-fused-hybrid), per iteration:
      Allgatherv of every rank's float64 contributions: 8 n (R - 1) bytes.
  Components (mpi-sparse, mpi-sparse-hybrid):
      subscription, once: 4 S bytes, where S = sum over ranks of the distinct remote
      vertices that appear in the rank's undirected rows;
      round k: 8 sum_{v changed in round k} subs(v) bytes, where subs(v) is the number of
      other ranks subscribed to v (at most 8 S per round). Rounds are simulated with the
      same Jacobi minimum-label rule, which does not depend on R.
  Triangles (mpi-adaptive, mpi-adaptive-hybrid), once:
      requests 4 Q bytes and replies 4 (Q + sum of requested row lengths) bytes, where Q
      counts each rank's distinct remote vertices in its forward rows (last entry excluded).
The small fixed-size Alltoall count exchanges (4 R (R - 1) bytes) and Allreduces are listed
separately. The PMPI profile (scripts/profile_mpi_hybrid.sh) measures the same quantities.
"""

import csv
import sys
from pathlib import Path

import numpy as np

GRAPHS = ("gap_kron_16384", "gap_urand_16384", "gap_kron_65536", "gap_urand_65536")
OUT = Path("results/gap_v1_model")


def load(path):
    with open(path, encoding="ascii") as source:
        n, m = map(int, source.readline().split())
        edges = np.loadtxt(source, dtype=np.int64, ndmin=2)
    assert edges.shape == (m, 2), path
    return n, edges


def dedupe(n, sources, targets):
    keys = np.unique(sources * n + targets)
    return keys // n, keys % n


def owners(n, ranks):
    bounds = np.array([n * r // ranks for r in range(ranks + 1)])
    return bounds, np.searchsorted(bounds, np.arange(n), side="right") - 1


def remote_pairs(rows, cols, owner):
    """Distinct (requesting rank, remote vertex) pairs for row entries owned elsewhere."""
    requester, target_owner = owner[rows], owner[cols]
    remote = requester != target_owner
    pairs = np.unique(requester[remote] * len(owner) + cols[remote])
    return pairs // len(owner), pairs % len(owner)


def main(data):
    OUT.mkdir(parents=True, exist_ok=True)
    rows_out, rounds_out = [], []
    for graph in GRAPHS:
        n, edges = load(Path(data) / f"{graph}.txt")
        src, dst = dedupe(n, edges[:, 0], edges[:, 1])
        # Components: undirected rows without self-loops (undirected_view(graph, false)).
        keep = src != dst
        u, v = dedupe(n, np.concatenate([src[keep], dst[keep]]), np.concatenate([dst[keep], src[keep]]))
        # Jacobi minimum-label rounds: the label of every vertex becomes the minimum over
        # itself and its neighbours' previous labels.
        labels = np.arange(n)
        changed_per_round = []
        while True:
            nxt = labels.copy()
            np.minimum.at(nxt, u, labels[v])
            changed = np.flatnonzero(nxt != labels)
            if changed.size == 0:
                break
            changed_per_round.append(changed)
            labels = nxt
        # Triangles: forward rows, row min(a, b) stores max(a, b) (undirected_view(graph, true)).
        fr, fc = dedupe(n, np.minimum(src[keep], dst[keep]), np.maximum(src[keep], dst[keep]))
        order = np.lexsort((fc, fr))
        fr, fc = fr[order], fc[order]
        length = np.bincount(fr, minlength=n)
        # The code skips each row's last entry when requesting rows.
        position = np.arange(len(fr)) - np.repeat(np.cumsum(length) - length, length)
        usable = position < length[fr] - 1
        for ranks in (2, 4):
            bounds, owner = owners(n, ranks)
            counts_bytes = 4 * ranks * (ranks - 1)
            # PageRank.
            pr_round = 8 * n * (ranks - 1)
            # Components.
            sub_rank, sub_vertex = remote_pairs(u, v, owner)
            subscriptions = len(sub_vertex)
            subs = np.bincount(sub_vertex, minlength=n)
            cc_rounds = [8 * int(subs[c].sum()) for c in changed_per_round]
            # Triangles.
            req_rank, req_vertex = remote_pairs(fr[usable], fc[usable], owner)
            requested = len(req_vertex)
            reply_ints = requested + int(length[req_vertex].sum())
            rows_out.append({
                "graph": graph, "ranks": ranks, "vertices": n,
                "pr_bytes_per_iteration": pr_round,
                "cc_subscriptions": subscriptions, "cc_subscribe_bytes": 4 * subscriptions,
                "cc_rounds": len(changed_per_round) + 1,
                "cc_update_bytes_total": sum(cc_rounds),
                "cc_update_bytes_bound": 8 * subscriptions * len(changed_per_round),
                "cc_label_payload_ints": sum(cc_rounds) // 4,
                "tc_requested_rows": requested, "tc_request_bytes": 4 * requested,
                "tc_reply_bytes": 4 * reply_ints,
                "alltoall_count_bytes": counts_bytes,
            })
            for k, b in enumerate(cc_rounds, 1):
                rounds_out.append({"graph": graph, "ranks": ranks, "round": k,
                                   "changed_vertices": len(changed_per_round[k - 1]),
                                   "update_bytes": b})
        print(graph, "done", flush=True)
    for name, rows in (("volume.csv", rows_out), ("cc_rounds.csv", rounds_out)):
        with (OUT / name).open("w", newline="", encoding="ascii") as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print((OUT / "volume.csv").read_text())


if __name__ == "__main__":
    main(sys.argv[1])
