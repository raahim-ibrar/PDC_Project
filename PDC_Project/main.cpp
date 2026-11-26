#include "pagerank.hpp"

using namespace noxans;

namespace {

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
