#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#include <omp.h>

namespace {

constexpr double damping = 0.85;
constexpr double tolerance = 1e-10;
constexpr int iteration_limit = 1000;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Store incoming edges in CSR: offset[v] to offset[v+1] lists sources for v.
struct Graph {
    std::vector<std::size_t> offset;
    std::vector<int> source;
    std::vector<std::size_t> out_degree;
};

Graph make_graph(int vertex_count, std::vector<std::pair<int, int>> edges) {
    if (vertex_count <= 0) {
        throw std::runtime_error("Vertex count must be positive.");
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    const auto n = static_cast<std::size_t>(vertex_count);
    Graph graph{std::vector<std::size_t>(n + 1), std::vector<int>(edges.size()),
                std::vector<std::size_t>(n)};
    for (const auto& [from, to] : edges) {
        ++graph.out_degree[from];
        ++graph.offset[static_cast<std::size_t>(to) + 1];
    }
    std::partial_sum(graph.offset.begin(), graph.offset.end(), graph.offset.begin());
    auto next = graph.offset;
    for (const auto& [from, to] : edges) {
        graph.source[next[to]++] = from;
    }
    return graph;
}

Graph read_graph(std::istream& input) {
    int vertices = 0;
    long long edge_count = 0;
    if (!(input >> vertices >> edge_count) || vertices <= 0 || edge_count < 0) {
        throw std::runtime_error("Expected a positive vertex count and a nonnegative edge count.");
    }

    std::vector<std::pair<int, int>> edges;
    for (long long i = 0; i < edge_count; ++i) {
        int from = 0;
        int to = 0;
        if (!(input >> from >> to) || from < 0 || from >= vertices || to < 0 || to >= vertices) {
            throw std::runtime_error("Expected an edge with two vertex IDs in [0, vertex_count).");
        }
        edges.emplace_back(from, to);
    }
    if (!(input >> std::ws).eof() || input.bad()) {
        throw std::runtime_error("Unexpected input after the declared edges.");
    }
    return make_graph(vertices, std::move(edges));
}

struct Result {
    std::vector<double> ranks;
    int iterations;
    double change;
    double iteration_ms;
    int threads;
};

double pull_rank(const Graph& graph, const std::vector<double>& contribution, int v, double base) {
    double incoming = 0.0;
    for (auto edge = graph.offset[v]; edge < graph.offset[v + 1]; ++edge) {
        incoming += contribution[graph.source[edge]];
    }
    return base + damping * incoming;
}

Result sequential_pagerank(const Graph& graph) {
    const int n = static_cast<int>(graph.out_degree.size());
    const double count = static_cast<double>(n);
    std::vector<double> ranks(n, 1.0 / count);
    std::vector<double> next(n);
    std::vector<double> contribution(n);
    const auto iteration_start = Clock::now();

    for (int iteration = 1; iteration <= iteration_limit; ++iteration) {
        double dangling_mass = 0.0;
        for (int v = 0; v < n; ++v) {
            if (graph.out_degree[v] == 0) {
                dangling_mass += ranks[v];
            } else {
                contribution[v] = ranks[v] / static_cast<double>(graph.out_degree[v]);
            }
        }

        // Every destination gathers from the previous iteration's contributions.
        const double base = (1.0 - damping + damping * dangling_mass) / count;
        double change = 0.0;
        for (int v = 0; v < n; ++v) {
            next[v] = pull_rank(graph, contribution, v, base);
            change += std::abs(next[v] - ranks[v]);
        }
        ranks.swap(next);
        if (change < tolerance) {
            return {std::move(ranks), iteration, change, elapsed_ms(iteration_start), 1};
        }
    }
    throw std::runtime_error("PageRank did not converge within 1000 iterations.");
}

enum class Schedule { serial, fixed, coarse, fine, balanced };
constexpr std::array schedules{Schedule::serial, Schedule::fixed, Schedule::coarse,
                               Schedule::fine, Schedule::balanced};
constexpr std::array names{"serial", "static", "dynamic16384", "dynamic256", "balanced"};

void partition(const Graph& graph, int team, std::vector<int>& bounds) {
    const int n = static_cast<int>(graph.out_degree.size());
    const std::uint64_t work = static_cast<std::uint64_t>(n) + graph.source.size();
    bounds.resize(static_cast<std::size_t>(team) + 1);
    bounds.back() = n;
    for (int t = 1; t < team; ++t) {
        // Compute ceil(work * t / team) without overflowing the product.
        const auto target = (work / team) * t + ((work % team) * t + team - 1) / team;
        int lo = bounds[t - 1];
        int hi = n;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (static_cast<std::uint64_t>(mid) + graph.offset[mid] < target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        bounds[t] = lo;
    }
}

struct ThreadWork {
    std::uint64_t edges = 0;
    double update_ms = 0.0;
};

Result parallel_pagerank(const Graph& graph, Schedule schedule, int requested,
                         std::vector<ThreadWork>* stats = nullptr) {
    const int n = static_cast<int>(graph.out_degree.size());
    const double count = static_cast<double>(n);
    std::vector<double> ranks(n, 1.0 / count), next(n), contribution(n);
    std::vector<int> bounds;
    int team = 0;
    int iterations = 0;
    bool done = false;
    double dangling_mass = 0.0;
    double change = 0.0;
    double iteration_ms = 0.0;
    Clock::time_point iteration_start;
    // One team per solve. Stats storage is reserved outside the OpenMP region.
    if (stats) {
        stats->assign(requested, {});
    }
    if (schedule == Schedule::balanced) {
        bounds.reserve(static_cast<std::size_t>(requested) + 1);
    }

    #pragma omp parallel num_threads(requested)
    {
        const int id = omp_get_thread_num();
        #pragma omp single
        {
            team = omp_get_num_threads();
            if (schedule == Schedule::balanced) {
                // The partition depends on the team the runtime actually created.
                partition(graph, team, bounds);
            }
            iteration_start = Clock::now();
        }

        while (true) {
            #pragma omp for schedule(static) reduction(+:dangling_mass)
            for (int v = 0; v < n; ++v) {
                if (graph.out_degree[v] == 0) {
                    dangling_mass += ranks[v];
                } else {
                    contribution[v] = ranks[v] / static_cast<double>(graph.out_degree[v]);
                }
            }
            const double base = (1.0 - damping + damping * dangling_mass) / count;
            const auto update_start = stats ? Clock::now() : Clock::time_point{};
            std::uint64_t edges = 0;
            const auto update = [&](int v) {
                next[v] = pull_rank(graph, contribution, v, base);
                if (stats) {
                    edges += graph.offset[v + 1] - graph.offset[v];
                }
                return std::abs(next[v] - ranks[v]);
            };
            if (schedule == Schedule::fixed) {
                #pragma omp for schedule(static) reduction(+:change) nowait
                for (int v = 0; v < n; ++v) {
                    change += update(v);
                }
            } else if (schedule == Schedule::coarse) {
                #pragma omp for schedule(dynamic, 16384) reduction(+:change) nowait
                for (int v = 0; v < n; ++v) {
                    change += update(v);
                }
            } else if (schedule == Schedule::fine) {
                #pragma omp for schedule(dynamic, 256) reduction(+:change) nowait
                for (int v = 0; v < n; ++v) {
                    change += update(v);
                }
            } else {
                #pragma omp for schedule(static, 1) reduction(+:change) nowait
                for (int range = 0; range < team; ++range) {
                    for (int v = bounds[range]; v < bounds[range + 1]; ++v) {
                        change += update(v);
                    }
                }
            }
            if (stats) {
                (*stats)[id].edges += edges;
                (*stats)[id].update_ms += elapsed_ms(update_start);
            }
            // Finish both the rank writes and the reduction before swapping buffers.
            #pragma omp barrier
            #pragma omp single
            {
                ranks.swap(next);
                ++iterations;
                done = change < tolerance || iterations == iteration_limit;
                if (done) {
                    iteration_ms = elapsed_ms(iteration_start);
                } else {
                    dangling_mass = 0.0;
                    change = 0.0;
                }
            }
            if (done) {
                break;
            }
        }
    }
    if (change >= tolerance) {
        throw std::runtime_error("Parallel PageRank did not converge.");
    }
    if (stats) {
        stats->resize(team);
    }
    return {std::move(ranks), iterations, change, iteration_ms, team};
}

// The verifier pushes scores along outgoing edges instead of gathering CSR rows.
// Build this view once, outside all timed trials.
Graph outgoing_view(const Graph& graph) {
    Graph outgoing{std::vector<std::size_t>(graph.offset.size()),
                   std::vector<int>(graph.source.size()), {}};
    std::partial_sum(graph.out_degree.begin(), graph.out_degree.end(), outgoing.offset.begin() + 1);
    auto cursor = outgoing.offset;
    const int n = static_cast<int>(graph.out_degree.size());
    for (int destination = 0; destination < n; ++destination) {
        for (auto edge = graph.offset[destination]; edge < graph.offset[destination + 1]; ++edge) {
            outgoing.source[cursor[graph.source[edge]]++] = destination;
        }
    }
    return outgoing;
}

double verify(const Graph& outgoing, const Result& result, const std::vector<double>& reference) {
    const auto& ranks = result.ranks;
    const auto n = ranks.size();
    double mass = 0.0;
    double dangling = 0.0;
    double difference = 0.0;
    std::vector<double> pushed(n);
    for (std::size_t v = 0; v < n; ++v) {
        if (!std::isfinite(ranks[v]) || ranks[v] < 0.0) {
            throw std::runtime_error("Invalid rank.");
        }
        mass += ranks[v];
        difference += std::abs(ranks[v] - reference[v]);
        const auto degree = outgoing.offset[v + 1] - outgoing.offset[v];
        if (degree == 0) {
            dangling += ranks[v];
        } else {
            const double share = ranks[v] / static_cast<double>(degree);
            for (auto e = outgoing.offset[v]; e < outgoing.offset[v + 1]; ++e) {
                pushed[outgoing.source[e]] += share;
            }
        }
    }
    const double base = (1.0 - damping + damping * dangling) / static_cast<double>(n);
    double residual = 0.0;
    for (std::size_t v = 0; v < n; ++v) {
        residual += std::abs(base + damping * pushed[v] - ranks[v]);
    }
    if (std::abs(mass - 1.0) > 1e-8 || difference > 1e-6 || residual >= 1e-4) {
        throw std::runtime_error("PageRank verification failed.");
    }
    return residual;
}

Graph read_file(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Could not open the graph file.");
    }
    return read_graph(input);
}

int parse_threads(std::string_view text) {
    int threads = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), threads);
    if (error != std::errc{} || end != text.data() + text.size() || threads < 1 ||
        threads > omp_get_num_procs()) {
        throw std::runtime_error("Thread count must be between 1 and the available logical processors.");
    }
    return threads;
}

void benchmark(const Graph& graph, int requested) {
    constexpr int trials = 16;
    const auto outgoing = outgoing_view(graph);
    const auto reference = sequential_pagerank(graph).ranks;
    std::cout << std::setprecision(12)
              << "vertices,edges,requested_threads,actual_threads,schedule,trial,total_ms,iteration_ms,iterations,residual\n";
    for (int trial = 0; trial <= trials; ++trial) {
        for (std::size_t index = 0; index < schedules.size(); ++index) {
            const auto which = (index + trial) % schedules.size();
            const auto start = Clock::now();
            const auto result = which == 0
                ? sequential_pagerank(graph)
                : parallel_pagerank(graph, schedules[which], requested);
            const auto total_ms = elapsed_ms(start);
            const auto residual = verify(outgoing, result, reference);
            if (trial != 0) {
                std::cout << graph.out_degree.size() << ',' << graph.source.size() << ','
                          << requested << ',' << result.threads << ',' << names[which] << ','
                          << trial << ',' << total_ms << ',' << result.iteration_ms << ','
                          << result.iterations << ',' << residual << '\n';
            }
        }
    }
}

void diagnose(const Graph& graph, int requested) {
    const auto outgoing = outgoing_view(graph);
    const auto reference = sequential_pagerank(graph).ranks;
    std::cout << "schedule,actual_threads,thread,iterations,edges,update_ms\n";
    for (std::size_t which = 1; which < schedules.size(); ++which) {
        std::vector<ThreadWork> stats;
        const auto result = parallel_pagerank(graph, schedules[which], requested, &stats);
        verify(outgoing, result, reference);
        for (int id = 0; id < result.threads; ++id) {
            std::cout << names[which] << ',' << result.threads << ',' << id << ','
                      << result.iterations << ',' << stats[id].edges << ',' << stats[id].update_ms << '\n';
        }
    }
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc == 4 && (std::string_view(argv[1]) == "--bench" || std::string_view(argv[1]) == "--diagnose")) {
            omp_set_dynamic(0);
            const auto graph = read_file(argv[2]);
            const auto threads = parse_threads(argv[3]);
            if (std::string_view(argv[1]) == "--bench") {
                benchmark(graph, threads);
            } else {
                diagnose(graph, threads);
            }
            return 0;
        }
        if (argc > 2) {
            throw std::runtime_error("Usage: PDC_Project [edge-list.txt] or PDC_Project --bench/--diagnose edge-list.txt threads");
        }
        Graph graph;
        if (argc == 2) {
            graph = read_file(argv[1]);
        } else {
            graph = make_graph(3, {{0, 1}, {1, 2}, {2, 0}});
            std::cout << "Demo graph: 0 -> 1 -> 2 -> 0\n";
        }
        const auto result = sequential_pagerank(graph);
        std::cout << "Vertices: " << result.ranks.size()
                  << "\nEdges: " << graph.source.size()
                  << "\nIterations: " << result.iterations
                  << "\nL1 update: " << result.change << '\n';
        std::cout << std::setprecision(12) << "vertex rank\n";
        for (std::size_t v = 0; v < result.ranks.size(); ++v) {
            std::cout << v << ' ' << result.ranks[v] << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
