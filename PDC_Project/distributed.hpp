#pragma once

#include "graph_kernels.hpp"

#include <limits>
#include <mpi.h>
#include <unordered_map>

namespace noxans {

struct Distribution {
    int rank;
    // Rank r owns vertices [bounds[r], bounds[r + 1]). Empty ranges are allowed.
    std::vector<int> bounds;
    std::vector<int> counts;
    // CSR row indices are local. The neighbor IDs in source are still global.
    Graph local;

    int begin() const { return bounds[rank]; }
    int size() const { return counts[rank]; }
    int vertices() const { return bounds.back(); }
    int owner(int vertex) const {
        // Skip repeated boundaries belonging to empty ranks.
        return static_cast<int>(std::upper_bound(bounds.begin(), bounds.end(), vertex)
                                - bounds.begin()) - 1;
    }
};

inline int mpi_count(std::size_t count) {
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Graph or message exceeds the MPI int count limit.");
    }
    return static_cast<int>(count);
}

inline Distribution distribute(const Graph& graph, int rank, int ranks, bool balanced,
                               bool needs_out_degree) {
    Distribution dist{rank, std::vector<int>(ranks + 1), std::vector<int>(ranks), {}};
    // Only rank 0 has the input graph. Broadcast the owner boundaries first.
    const int vertex_count = mpi_count(graph.out_degree.size());
    if (rank == 0) {
        mpi_count(graph.source.size());
        if (balanced) {
            partition(graph, ranks, dist.bounds);
        } else {
            for (int r = 0; r <= ranks; ++r) {
                dist.bounds[r] = static_cast<int>(static_cast<std::int64_t>(vertex_count) * r / ranks);
            }
        }
    }
    MPI_Bcast(dist.bounds.data(), mpi_count(dist.bounds.size()), MPI_INT, 0, MPI_COMM_WORLD);
    for (int r = 0; r < ranks; ++r) {
        dist.counts[r] = dist.bounds[r + 1] - dist.bounds[r];
    }
    // Scatter row lengths and edge slices separately so each rank can rebuild
    // its own CSR offsets starting at zero.
    std::vector<int> row_lengths, out_degrees, edge_counts, edge_offsets;
    if (rank == 0) {
        row_lengths.resize(vertex_count);
        for (int v = 0; v < vertex_count; ++v) {
            row_lengths[v] = mpi_count(graph.offset[v + 1] - graph.offset[v]);
        }
        if (needs_out_degree) {
            out_degrees.assign(graph.out_degree.begin(), graph.out_degree.end());
        }
        for (int r = 0; r < ranks; ++r) {
            const auto first = graph.offset[dist.bounds[r]];
            edge_offsets.push_back(mpi_count(first));
            edge_counts.push_back(mpi_count(graph.offset[dist.bounds[r + 1]] - first));
        }
    }
    std::vector<int> local_lengths(dist.size());
    MPI_Scatterv(row_lengths.data(), dist.counts.data(), dist.bounds.data(), MPI_INT,
                 local_lengths.data(), dist.size(), MPI_INT, 0, MPI_COMM_WORLD);
    dist.local.offset.resize(static_cast<std::size_t>(dist.size()) + 1);
    std::partial_sum(local_lengths.begin(), local_lengths.end(), dist.local.offset.begin() + 1);
    dist.local.source.resize(dist.local.offset.back());
    MPI_Scatterv(graph.source.data(), edge_counts.data(), edge_offsets.data(), MPI_INT,
                 dist.local.source.data(), mpi_count(dist.local.source.size()),
                 MPI_INT, 0, MPI_COMM_WORLD);
    if (needs_out_degree) {
        std::vector<int> local_degrees(dist.size());
        MPI_Scatterv(out_degrees.data(), dist.counts.data(), dist.bounds.data(), MPI_INT,
                     local_degrees.data(), dist.size(), MPI_INT, 0, MPI_COMM_WORLD);
        dist.local.out_degree.assign(local_degrees.begin(), local_degrees.end());
    }
    return dist;
}

template <bool Fused = false, bool Hybrid = false>
Result mpi_pagerank(const Distribution& dist, double convergence_tolerance = tolerance) {
    static_assert(!Hybrid || Fused, "The hybrid mode uses fused reductions.");
    const int vertex_count = dist.vertices();
    std::vector<double> local_scores(dist.size(), 1.0 / vertex_count);
    std::vector<double> local_contributions(dist.size());
    std::vector<double> global_contributions(vertex_count);
    double dangling_mass = 0.0;
    if constexpr (Fused) {
        // Uniform initial scores make dangling mass equal to the fraction of
        // vertices with no outgoing edges. Later rounds carry it forward.
        const auto local_sinks = std::count(dist.local.out_degree.begin(), dist.local.out_degree.end(), 0);
        dangling_mass = static_cast<double>(local_sinks) / vertex_count;
        MPI_Allreduce(MPI_IN_PLACE, &dangling_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    for (int iteration = 1; iteration <= iteration_limit; ++iteration) {
        if constexpr (!Fused) {
            dangling_mass = 0.0;
        }
        for (int i = 0; i < dist.size(); ++i) {
            const auto degree = dist.local.out_degree[i];
            local_contributions[i] = degree ? local_scores[i] / static_cast<double>(degree) : 0.0;
            if constexpr (!Fused) {
                if (degree == 0) {
                    dangling_mass += local_scores[i];
                }
            }
        }
        if constexpr (!Fused) {
            MPI_Allreduce(MPI_IN_PLACE, &dangling_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }
        // A local incoming row can refer to any global vertex.
        MPI_Allgatherv(local_contributions.data(), dist.size(), MPI_DOUBLE, global_contributions.data(),
                       dist.counts.data(), dist.bounds.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        // The gathered snapshot lets each rank overwrite its scores in place.
        const double base = (1.0 - damping + damping * dangling_mass) / vertex_count;
        const auto update_score = [&](int i) {
            const double updated = pull_rank(dist.local, global_contributions, i, base);
            const double delta = std::abs(updated - local_scores[i]);
            local_scores[i] = updated;
            return delta;
        };
        double error = 0.0;
        double next_dangling = 0.0;
        if constexpr (Hybrid) {
            // The team size follows OMP_NUM_THREADS. MPI calls stay outside
            // the parallel region, on the main thread (MPI_THREAD_FUNNELED).
            #pragma omp parallel for schedule(static) reduction(+:error,next_dangling)
            for (int i = 0; i < dist.size(); ++i) {
                error += update_score(i);
                if (dist.local.out_degree[i] == 0) {
                    next_dangling += local_scores[i];
                }
            }
        } else {
            for (int i = 0; i < dist.size(); ++i) {
                error += update_score(i);
                if constexpr (Fused) {
                    if (dist.local.out_degree[i] == 0) {
                        next_dangling += local_scores[i];
                    }
                }
            }
        }
        // In fused mode both sums travel together. Every rank sees the same
        // error and decides to stop on the same iteration.
        std::array<double, 2> sums{error, next_dangling};
        MPI_Allreduce(MPI_IN_PLACE, sums.data(), Fused ? 2 : 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const double change = sums[0];
        if constexpr (Fused) {
            dangling_mass = sums[1];
        }
        if (change < convergence_tolerance) {
            Result result{};
            result.iterations = iteration;
            result.change = change;
            if (dist.rank == 0) {
                result.ranks.resize(vertex_count);
            }
            MPI_Gatherv(local_scores.data(), dist.size(), MPI_DOUBLE, result.ranks.data(),
                        dist.counts.data(), dist.bounds.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            return result;
        }
    }
    throw std::runtime_error("MPI PageRank did not converge.");
}

template <bool Jump = false>
Components mpi_components(const Distribution& dist) {
    // The full exchange keeps every vertex's previous label on every rank.
    std::vector<int> labels(dist.vertices()), next_local_labels(dist.size());
    std::iota(labels.begin(), labels.end(), 0);
    for (int iteration = 1;; ++iteration) {
        int changed = 0;
        for (int i = 0; i < dist.size(); ++i) {
            const int v = dist.begin() + i;
            next_local_labels[i] = next_label<Jump>(v, neighbors(dist.local, i), labels);
            changed |= next_local_labels[i] != labels[v];
        }
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_BOR, MPI_COMM_WORLD);
        if (!changed) {
            const auto payload = static_cast<std::uint64_t>(iteration - 1) * dist.size()
                * (dist.counts.size() - 1);
            return {std::move(labels), iteration, payload};
        }
        MPI_Allgatherv(next_local_labels.data(), dist.size(), MPI_INT, labels.data(), dist.counts.data(),
                       dist.bounds.data(), MPI_INT, MPI_COMM_WORLD);
    }
}

struct Messages {
    // Rank-indexed slices into the flat MPI buffer.
    std::vector<int> counts;
    std::vector<int> offsets;
    std::vector<int> values;

    std::span<const int> from(int rank) const {
        return std::span<const int>(values).subspan(offsets[rank], counts[rank]);
    }
};

inline Messages exchange(const std::vector<std::vector<int>>& outgoing) {
    const auto ranks = outgoing.size();
    Messages send{std::vector<int>(ranks), std::vector<int>(ranks), {}};
    Messages receive{std::vector<int>(ranks), std::vector<int>(ranks), {}};
    for (std::size_t r = 0; r < ranks; ++r) {
        send.offsets[r] = mpi_count(send.values.size());
        send.counts[r] = mpi_count(outgoing[r].size());
        send.values.insert(send.values.end(), outgoing[r].begin(), outgoing[r].end());
    }
    mpi_count(send.values.size());
    // Exchange lengths first so each rank can allocate and index its receive buffer.
    MPI_Alltoall(send.counts.data(), 1, MPI_INT, receive.counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::size_t total = 0;
    for (std::size_t r = 0; r < ranks; ++r) {
        receive.offsets[r] = mpi_count(total);
        total += receive.counts[r];
    }
    receive.values.resize(mpi_count(total));
    MPI_Alltoallv(send.values.data(), send.counts.data(), send.offsets.data(), MPI_INT,
                  receive.values.data(), receive.counts.data(), receive.offsets.data(),
                  MPI_INT, MPI_COMM_WORLD);
    return receive;
}

inline void deduplicate_requests(std::vector<std::vector<int>>& requests) {
    for (auto& request : requests) {
        std::sort(request.begin(), request.end());
        request.erase(std::unique(request.begin(), request.end()), request.end());
    }
}

// Ask each owner for the remote labels used by our local rows. The requests
// we receive tell us which peers want updates for our own vertices.
inline Messages subscribe_to_remote_labels(const Distribution& dist) {
    const int ranks = mpi_count(dist.counts.size());
    std::vector<std::vector<int>> requests(ranks);
    for (int neighbor : dist.local.source) {
        const int owner = dist.owner(neighbor);
        if (owner != dist.rank) {
            requests[owner].push_back(neighbor);
        }
    }
    deduplicate_requests(requests);
    return exchange(requests);
}

inline Components mpi_components_sparse(const Distribution& dist) {
    const int ranks = mpi_count(dist.counts.size());
    const auto subscribers = subscribe_to_remote_labels(dist);
    // Local and remote labels both start at their vertex IDs.
    std::vector<int> labels(dist.vertices()), next_local_labels(dist.size());
    std::iota(labels.begin(), labels.end(), 0);
    std::vector<std::vector<int>> updates(ranks);
    std::uint64_t payload = 0;
    for (int iteration = 1;; ++iteration) {
        int changed = 0;
        for (int i = 0; i < dist.size(); ++i) {
            const int v = dist.begin() + i;
            next_local_labels[i] = next_label(v, neighbors(dist.local, i), labels);
            changed |= next_local_labels[i] != labels[v];
        }
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_BOR, MPI_COMM_WORLD);
        if (!changed) {
            // Each owner supplies its final labels for rank 0's verifier.
            Components result{{}, iteration, payload};
            if (dist.rank == 0) {
                result.labels.resize(dist.vertices());
            }
            MPI_Gatherv(next_local_labels.data(), dist.size(), MPI_INT, result.labels.data(),
                        dist.counts.data(), dist.bounds.data(), MPI_INT, 0, MPI_COMM_WORLD);
            return result;
        }
        // Each subscriber gets (vertex, new label) pairs for changes it needs.
        for (int r = 0; r < ranks; ++r) {
            updates[r].clear();
            for (int v : subscribers.from(r)) {
                const int new_label = next_local_labels[v - dist.begin()];
                if (new_label != labels[v]) {
                    updates[r].push_back(v);
                    updates[r].push_back(new_label);
                }
            }
            payload += updates[r].size();
        }
        // Publish the local and requested remote labels before the next round.
        std::copy(next_local_labels.begin(), next_local_labels.end(), labels.begin() + dist.begin());
        const auto received = exchange(updates);
        for (std::size_t i = 0; i < received.values.size(); i += 2) {
            labels[received.values[i]] = received.values[i + 1];
        }
    }
}

// mpi-sparse with the local label update split across an OpenMP team per rank.
//
// Race freedom: in each round, threads only READ `labels` (the previous
// round's labels) and each thread WRITES only its own entries of
// `next_local_labels`, so no two threads touch the same element. This is the
// same Jacobi-style update as mpi-sparse, so it takes the same number of rounds.
//
// MPI_THREAD_FUNNELED: every MPI call is made by the main thread, outside the
// parallel region. The region ends (with its implicit barrier) before the
// main thread merges results and talks to other ranks.
inline Components mpi_components_sparse_hybrid(const Distribution& dist) {
    const int ranks = mpi_count(dist.counts.size());
    const auto subscribers = subscribe_to_remote_labels(dist);
    // Invert the subscriber lists once: for each local vertex, the ranks that
    // need its label. A round then only visits the vertices that changed.
    std::vector<std::vector<int>> subscribers_of(dist.size());
    for (int r = 0; r < ranks; ++r) {
        for (int v : subscribers.from(r)) {
            subscribers_of[v - dist.begin()].push_back(r);
        }
    }
    std::vector<int> labels(dist.vertices()), next_local_labels(dist.size());
    std::iota(labels.begin(), labels.end(), 0);
    // Each thread records the local vertices whose label it changed.
    std::vector<std::vector<int>> changed_by_thread(omp_get_max_threads());
    std::vector<int> changed_vertices;
    std::vector<std::vector<int>> updates(ranks);
    std::uint64_t payload = 0;
    for (int iteration = 1;; ++iteration) {
        #pragma omp parallel
        {
            auto& changed_here = changed_by_thread[omp_get_thread_num()];
            changed_here.clear();
            // Kron rows vary widely in length, so threads take chunks dynamically.
            #pragma omp for schedule(dynamic, 256)
            for (int i = 0; i < dist.size(); ++i) {
                const int v = dist.begin() + i;
                next_local_labels[i] = next_label(v, neighbors(dist.local, i), labels);
                if (next_local_labels[i] != labels[v]) {
                    changed_here.push_back(i);
                }
            }
        }
        // Back on the main thread: merge the per-thread lists.
        changed_vertices.clear();
        for (const auto& list : changed_by_thread) {
            changed_vertices.insert(changed_vertices.end(), list.begin(), list.end());
        }
        int changed = changed_vertices.empty() ? 0 : 1;
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_BOR, MPI_COMM_WORLD);
        if (!changed) {
            // Each owner supplies its final labels for rank 0's verifier.
            Components result{{}, iteration, payload};
            if (dist.rank == 0) {
                result.labels.resize(dist.vertices());
            }
            MPI_Gatherv(next_local_labels.data(), dist.size(), MPI_INT, result.labels.data(),
                        dist.counts.data(), dist.bounds.data(), MPI_INT, 0, MPI_COMM_WORLD);
            return result;
        }
        // Each subscriber gets (vertex, new label) pairs for changes it needs,
        // the same messages mpi-sparse sends.
        for (auto& message : updates) {
            message.clear();
        }
        for (int i : changed_vertices) {
            const int v = dist.begin() + i;
            for (int r : subscribers_of[i]) {
                updates[r].push_back(v);
                updates[r].push_back(next_local_labels[i]);
            }
            // Publish the local label for the next round.
            labels[v] = next_local_labels[i];
        }
        for (const auto& message : updates) {
            payload += message.size();
        }
        const auto received = exchange(updates);
        for (std::size_t i = 0; i < received.values.size(); i += 2) {
            labels[received.values[i]] = received.values[i + 1];
        }
    }
}

// Hybrid mode counts the local rows with an OpenMP team of `threads` workers.
// A value of 0 means the OpenMP default, which follows OMP_NUM_THREADS.
template <bool Hybrid = false>
std::uint64_t mpi_triangle_count(const Distribution& dist, bool adaptive, int threads = 0) {
    const int ranks = mpi_count(dist.counts.size());
    std::vector<std::vector<int>> requests(ranks);
    std::vector<std::vector<int>> replies(ranks);
    for (int i = 0; i < dist.size(); ++i) {
        const auto row = neighbors(dist.local, i);
        // Only request rows that can be intersected with a nonempty suffix.
        for (std::size_t j = 0; j + 1 < row.size(); ++j) {
            const int owner = dist.owner(row[j]);
            if (owner != dist.rank) {
                requests[owner].push_back(row[j]);
            }
        }
    }
    deduplicate_requests(requests);
    const auto incoming_requests = exchange(requests);
    // Send each row as [length, neighbor IDs] in the order it was requested.
    for (int r = 0; r < ranks; ++r) {
        for (int vertex : incoming_requests.from(r)) {
            const auto row = neighbors(dist.local, vertex - dist.begin());
            replies[r].push_back(mpi_count(row.size()));
            replies[r].insert(replies[r].end(), row.begin(), row.end());
        }
    }
    const auto received_rows = exchange(replies);
    // These spans borrow the receive buffer, which stays alive through counting.
    std::unordered_map<int, std::span<const int>> remote_rows;
    for (int r = 0; r < ranks; ++r) {
        auto message = received_rows.from(r);
        for (int vertex : requests[r]) {
            const auto length = static_cast<std::size_t>(message.front());
            remote_rows.emplace(vertex, message.subspan(1, length));
            message = message.subspan(length + 1);
        }
    }
    // Hybrid workers share a read-only view. All MPI exchanges are finished.
    const auto& remote = remote_rows;
    const auto row_for_vertex = [&](int vertex) {
        if (vertex >= dist.begin() && vertex < dist.begin() + dist.size()) {
            return neighbors(dist.local, vertex - dist.begin());
        }
        return remote.at(vertex);
    };
    std::uint64_t local_count = 0;
    if constexpr (Hybrid) {
        const int team = threads > 0 ? threads : omp_get_max_threads();
        // Row costs vary with degree, so threads take 64-row chunks dynamically.
        // Each thread sums privately and OpenMP adds the sums at the end.
        #pragma omp parallel for num_threads(team) schedule(dynamic, 64) reduction(+:local_count)
        for (int i = 0; i < dist.size(); ++i) {
            local_count += count_row_triangles(neighbors(dist.local, i), row_for_vertex, adaptive);
        }
    } else {
        for (int i = 0; i < dist.size(); ++i) {
            local_count += count_row_triangles(neighbors(dist.local, i), row_for_vertex, adaptive);
        }
    }
    std::uint64_t total = 0;
    MPI_Reduce(&local_count, &total, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    return total;
}

} // namespace noxans
