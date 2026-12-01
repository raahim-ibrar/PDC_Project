#pragma once

#include "pagerank.hpp"

#include <span>

namespace noxans {

// The rows hold incoming, outgoing, or forward neighbors depending on how
// the caller prepared the graph. This view borrows a row from the CSR array.
inline std::span<const int> neighbors(const Graph& graph, int vertex) {
    return std::span<const int>(graph.source).subspan(
        graph.offset[vertex], graph.offset[vertex + 1] - graph.offset[vertex]);
}

inline Graph undirected_view(const Graph& graph, bool forward_only) {
    const int n = static_cast<int>(graph.out_degree.size());
    std::vector<std::pair<int, int>> edges;
    for (int v = 0; v < n; ++v) {
        for (int u : neighbors(graph, v)) {
            if (u == v) {
                continue;
            }
            if (forward_only) {
                // The incoming CSR row at min(u,v) stores max(u,v).
                edges.emplace_back(std::max(u, v), std::min(u, v));
            } else {
                edges.emplace_back(u, v);
                edges.emplace_back(v, u);
            }
        }
    }
    return make_graph(n, std::move(edges));
}

template <typename Emit>
void merge_neighbors(std::span<const int> incoming, std::span<const int> outgoing,
                     int vertex, Emit emit) {
    // Both rows are sorted. An edge in both directions contributes one neighbor.
    std::size_t in_index = 0;
    std::size_t out_index = 0;
    while (in_index < incoming.size() || out_index < outgoing.size()) {
        int neighbor;
        if (out_index == outgoing.size() ||
            (in_index < incoming.size() && incoming[in_index] < outgoing[out_index])) {
            neighbor = incoming[in_index++];
        } else {
            neighbor = outgoing[out_index++];
            if (in_index < incoming.size() && incoming[in_index] == neighbor) {
                ++in_index;
            }
        }
        if (neighbor != vertex) {
            emit(neighbor);
        }
    }
}

inline Graph merge_undirected_rows(const Graph& graph, int workers) {
    const int n = static_cast<int>(graph.out_degree.size());
    const auto outgoing = outgoing_view(graph);
    Graph result{std::vector<std::size_t>(n + 1), {}, std::vector<std::size_t>(n)};
    // Count first, then use a prefix sum to give each row its own write range.
    #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
    for (int v = 0; v < n; ++v) {
        merge_neighbors(neighbors(graph, v), neighbors(outgoing, v), v,
                        [&](int) { ++result.out_degree[v]; });
    }
    std::partial_sum(result.out_degree.begin(), result.out_degree.end(), result.offset.begin() + 1);
    result.source.resize(result.offset.back());
    #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
    for (int v = 0; v < n; ++v) {
        auto index = result.offset[v];
        merge_neighbors(neighbors(graph, v), neighbors(outgoing, v), v,
                        [&](int u) { result.source[index++] = u; });
    }
    return result;
}

inline Graph oriented_rows(const Graph& graph, bool degree_order, int workers) {
    const int n = static_cast<int>(graph.out_degree.size());
    // Map IDs in both directions so the new rows can read the old adjacency.
    std::vector<int> old_id(n), new_id(n);
    std::iota(old_id.begin(), old_id.end(), 0);
    if (degree_order) {
        std::sort(old_id.begin(), old_id.end(), [&](int a, int b) {
            return std::pair(graph.out_degree[a], a) < std::pair(graph.out_degree[b], b);
        });
    }
    for (int v = 0; v < n; ++v) {
        new_id[old_id[v]] = v;
    }
    Graph result{std::vector<std::size_t>(n + 1), {}, std::vector<std::size_t>(n)};
    // Count only edges toward higher new IDs, then reserve each row's slice.
    #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
    for (int v = 0; v < n; ++v) {
        for (int u : neighbors(graph, old_id[v])) {
            result.offset[v + 1] += new_id[u] > v;
        }
    }
    std::partial_sum(result.offset.begin(), result.offset.end(), result.offset.begin());
    result.source.resize(result.offset.back());
    #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
    for (int v = 0; v < n; ++v) {
        const auto begin = result.offset[v];
        auto index = begin;
        for (int u : neighbors(graph, old_id[v])) {
            if (new_id[u] > v) {
                result.source[index++] = new_id[u];
            }
        }
        if (degree_order) {
            std::sort(result.source.begin() + begin, result.source.begin() + index);
        }
    }
    for (int u : result.source) {
        ++result.out_degree[u];
    }
    return result;
}

template <bool Jump = false>
int next_label(int vertex, std::span<const int> adjacent, const std::vector<int>& labels) {
    int label = labels[vertex];
    for (int neighbor : adjacent) {
        label = std::min(label, labels[neighbor]);
    }
    if constexpr (Jump) {
        // Read only the previous round. Each label still belongs to this component.
        return labels[label];
    }
    return label;
}

struct Components {
    std::vector<int> labels;
    int iterations;
    std::uint64_t label_payload_ints = 0;
};

template <bool Jump = false>
Components components(const Graph& graph, bool parallel, int workers) {
    const int n = static_cast<int>(graph.out_degree.size());
    std::vector<int> labels(n), next(n);
    std::iota(labels.begin(), labels.end(), 0);
    for (int iteration = 1;; ++iteration) {
        int changed = 0;
        // Read last round's labels and write each vertex's next label separately.
        if (parallel) {
            #pragma omp parallel for num_threads(workers) schedule(static) reduction(|:changed)
            for (int v = 0; v < n; ++v) {
                next[v] = next_label<Jump>(v, neighbors(graph, v), labels);
                changed |= next[v] != labels[v];
            }
        } else {
            for (int v = 0; v < n; ++v) {
                next[v] = next_label<Jump>(v, neighbors(graph, v), labels);
                changed |= next[v] != labels[v];
            }
        }
        if (!changed) {
            return {std::move(labels), iteration};
        }
        labels.swap(next);
    }
}

// Use a different algorithm to verify label propagation.
inline std::vector<int> union_find_labels(const Graph& graph) {
    const int n = static_cast<int>(graph.out_degree.size());
    std::vector<int> parent(n), sizes(n, 1), minimum(n, n), labels(n);
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](int v) {
        while (parent[v] != v) {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    };
    for (int v = 0; v < n; ++v) {
        for (int u : neighbors(graph, v)) {
            int a = root(v);
            int b = root(u);
            if (a != b) {
                if (sizes[a] < sizes[b]) {
                    std::swap(a, b);
                }
                parent[b] = a;
                sizes[a] += sizes[b];
            }
        }
    }
    for (int v = 0; v < n; ++v) {
        const int r = root(v);
        minimum[r] = std::min(minimum[r], v);
    }
    for (int v = 0; v < n; ++v) {
        labels[v] = minimum[root(v)];
    }
    return labels;
}

template <typename Row>
std::uint64_t count_row_triangles(std::span<const int> forward, Row row_for_vertex, bool adaptive) {
    constexpr std::size_t binary_search_ratio = 8;
    std::uint64_t count = 0;
    // For u < v < w, look for w after v in u's row and in v's forward row.
    for (std::size_t j = 0; j + 1 < forward.size(); ++j) {
        const auto neighbor_row = row_for_vertex(forward[j]);
        if (adaptive) {
            auto shorter = forward.subspan(j + 1);
            auto longer = neighbor_row;
            if (shorter.size() > longer.size()) {
                std::swap(shorter, longer);
            }
            // For very uneven lists, search for the short list's entries one by one.
            if (shorter.empty() || longer.size() / shorter.size() >= binary_search_ratio) {
                for (int vertex : shorter) {
                    count += std::binary_search(longer.begin(), longer.end(), vertex);
                }
                continue;
            }
        }
        std::size_t u_index = j + 1;
        std::size_t v_index = 0;
        while (u_index < forward.size() && v_index < neighbor_row.size()) {
            if (forward[u_index] < neighbor_row[v_index]) {
                ++u_index;
            } else if (neighbor_row[v_index] < forward[u_index]) {
                ++v_index;
            } else {
                ++count;
                ++u_index;
                ++v_index;
            }
        }
    }
    return count;
}

inline std::uint64_t triangle_count(const Graph& graph, bool parallel, int workers,
                                    bool adaptive = false) {
    const int n = static_cast<int>(graph.out_degree.size());
    const auto row = [&](int v) { return neighbors(graph, v); };
    std::uint64_t count = 0;
    if (parallel) {
        #pragma omp parallel for num_threads(workers) schedule(dynamic, 64) reduction(+:count)
        for (int v = 0; v < n; ++v) {
            count += count_row_triangles(row(v), row, adaptive);
        }
    } else {
        for (int v = 0; v < n; ++v) {
            count += count_row_triangles(row(v), row, adaptive);
        }
    }
    return count;
}

inline std::uint64_t brute_force_triangles(const Graph& undirected) {
    const int n = static_cast<int>(undirected.out_degree.size());
    const auto linked = [&](int v, int u) {
        const auto row = neighbors(undirected, v);
        return std::binary_search(row.begin(), row.end(), u);
    };
    std::uint64_t count = 0;
    for (int a = 0; a < n; ++a) {
        for (int b = a + 1; b < n; ++b) {
            if (linked(a, b)) {
                for (int c = b + 1; c < n; ++c) {
                    count += linked(a, c) && linked(b, c);
                }
            }
        }
    }
    return count;
}

} // namespace noxans
