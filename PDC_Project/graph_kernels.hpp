#pragma once

#include "pagerank.hpp"

#include <span>

namespace noxans {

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

inline int next_label(int vertex, std::span<const int> adjacent, const std::vector<int>& labels) {
    int label = labels[vertex];
    for (int neighbor : adjacent) {
        label = std::min(label, labels[neighbor]);
    }
    return label;
}

struct Components {
    std::vector<int> labels;
    int iterations;
    std::uint64_t label_payload_ints = 0;
};

inline Components components(const Graph& graph, bool parallel, int workers) {
    const int n = static_cast<int>(graph.out_degree.size());
    std::vector<int> labels(n), next(n);
    std::iota(labels.begin(), labels.end(), 0);
    for (int iteration = 1;; ++iteration) {
        int changed = 0;
        if (parallel) {
            #pragma omp parallel for num_threads(workers) schedule(static) reduction(|:changed)
            for (int v = 0; v < n; ++v) {
                next[v] = next_label(v, neighbors(graph, v), labels);
                changed |= next[v] != labels[v];
            }
        } else {
            for (int v = 0; v < n; ++v) {
                next[v] = next_label(v, neighbors(graph, v), labels);
                changed |= next[v] != labels[v];
            }
        }
        if (!changed) {
            return {std::move(labels), iteration};
        }
        labels.swap(next);
    }
}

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
std::uint64_t count_row_triangles(std::span<const int> forward, Row row, bool adaptive) {
    std::uint64_t count = 0;
    for (std::size_t j = 0; j + 1 < forward.size(); ++j) {
        const auto other = row(forward[j]);
        if (adaptive) {
            auto shorter = forward.subspan(j + 1);
            auto longer = other;
            if (shorter.size() > longer.size()) {
                std::swap(shorter, longer);
            }
            if (shorter.empty() || longer.size() / shorter.size() >= 8) {
                for (int vertex : shorter) {
                    count += std::binary_search(longer.begin(), longer.end(), vertex);
                }
                continue;
            }
        }
        std::size_t a = j + 1;
        std::size_t b = 0;
        while (a < forward.size() && b < other.size()) {
            if (forward[a] < other[b]) {
                ++a;
            } else if (other[b] < forward[a]) {
                ++b;
            } else {
                ++count;
                ++a;
                ++b;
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
