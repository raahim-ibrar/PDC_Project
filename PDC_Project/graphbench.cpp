#include "distributed.hpp"

#include <string>
#include <variant>

namespace {

using namespace noxans;

enum class Kernel { pr, cc, tc };
using Answer = std::variant<Result, Components, std::uint64_t>;

struct Options {
    Kernel kernel;
    std::string_view name;
    const char* path;
    std::string_view backend;
    int workers;
    int trials;
};

int positive_integer(std::string_view text) {
    int value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < 1) {
        throw std::runtime_error("Workers and trials must be positive integers.");
    }
    return value;
}

Options parse(int argc, char** argv) {
    if (argc < 5 || argc > 6) {
        throw std::runtime_error(
            "Usage: graphbench {pr|cc|tc} GRAPH {serial|omp|omp-balanced|omp-dynamic16384|"
            "omp-dynamic256|omp-dynamic1024|omp-guided|omp-simd|mpi|mpi-balanced|mpi-fused|mpi-fused-balanced|"
            "mpi-fused-hybrid|mpi-sparse|omp-adaptive|mpi-adaptive|omp-csr|mpi-csr|"
            "omp-csr-jump|mpi-csr-jump|omp-degree|mpi-degree|mpi-degree-hybrid|serial-csr|"
            "serial-degree} WORKERS [TRIALS]");
    }
    const std::string_view name = argv[1];
    Kernel kernel;
    if (name == "pr") {
        kernel = Kernel::pr;
    } else if (name == "cc") {
        kernel = Kernel::cc;
    } else if (name == "tc") {
        kernel = Kernel::tc;
    } else {
        throw std::runtime_error("Kernel must be pr, cc, or tc.");
    }
    const std::string_view backend = argv[3];
    if (backend != "serial" && backend != "omp" && backend != "mpi"
        && !(kernel == Kernel::pr && (backend == "omp-balanced"
            || backend == "omp-dynamic16384" || backend == "omp-dynamic256"
            || backend == "mpi-balanced" || backend == "omp-guided" || backend == "omp-simd"
            || backend == "omp-dynamic1024"
            || backend == "mpi-fused" || backend == "mpi-fused-balanced"
            || backend == "mpi-fused-hybrid"))
        && !(kernel != Kernel::pr && (backend == "omp-csr" || backend == "mpi-csr"
            || backend == "serial-csr"))
        && !(kernel == Kernel::cc && (backend == "mpi-sparse" || backend == "omp-csr-jump"
            || backend == "mpi-csr-jump"))
        && !(kernel == Kernel::tc && (backend == "omp-adaptive" || backend == "mpi-adaptive"
            || backend == "omp-degree" || backend == "mpi-degree" || backend == "mpi-degree-hybrid"
            || backend == "serial-degree"))) {
        throw std::runtime_error("Invalid backend for this kernel.");
    }
    const int workers = positive_integer(argv[4]);
    if (backend.starts_with("serial") && workers != 1) {
        throw std::runtime_error("The serial backend uses one worker.");
    }
    if (backend.starts_with("omp")
        && workers > std::min(omp_get_num_procs(), omp_get_thread_limit())) {
        throw std::runtime_error("Requested OpenMP workers exceed the available limit.");
    }
    if (backend.ends_with("-hybrid") && std::min(omp_get_num_procs(), omp_get_thread_limit()) < 2) {
        throw std::runtime_error("Hybrid modes require two OpenMP threads per rank.");
    }
    return {kernel, name, argv[2], backend, workers, argc == 6 ? positive_integer(argv[5]) : 16};
}

struct Input {
    Graph graph;
    Graph outgoing;
    Answer reference;
};

Input load(const Options& options) {
    Graph graph = read_file(options.path);
    if (options.kernel == Kernel::pr) {
        auto outgoing = outgoing_view(graph);
        auto reference = sequential_pagerank(graph);
        return {std::move(graph), std::move(outgoing), std::move(reference)};
    }
    if (options.kernel == Kernel::cc) {
        auto labels = union_find_labels(graph);
        return {std::move(graph), {}, Components{std::move(labels), 0}};
    }
    auto forward = undirected_view(graph, true);
    const auto count = graph.out_degree.size() <= 64
        ? brute_force_triangles(undirected_view(graph, false))
        : triangle_count(forward, false, 1);
    return {std::move(graph), {}, count};
}

const Graph& prepare(const Options& options, const Graph& input, Graph& converted) {
    if (options.kernel == Kernel::pr) {
        return input;
    }
    const bool degree_order = options.backend.ends_with("-degree") || options.backend == "mpi-degree-hybrid";
    if (options.backend.ends_with("-csr") || options.backend.ends_with("-csr-jump") || degree_order) {
        const int threads = options.backend.starts_with("omp") ? options.workers : 1;
        auto merged = merge_undirected_rows(input, threads);
        converted = options.kernel == Kernel::tc
            ? oriented_rows(merged, degree_order, threads) : std::move(merged);
    } else {
        converted = undirected_view(input, options.kernel == Kernel::tc);
    }
    return converted;
}

Answer solve_local(const Options& options, const Graph& graph) {
    const bool parallel = options.backend.starts_with("omp");
    if (options.kernel == Kernel::cc) {
        if (options.backend == "omp-csr-jump") {
            return components<true>(graph, parallel, options.workers);
        }
        return components(graph, parallel, options.workers);
    }
    if (options.kernel == Kernel::tc) {
        return triangle_count(graph, parallel, options.workers, options.backend == "omp-adaptive");
    }
    if (!parallel) {
        return sequential_pagerank(graph);
    }
    auto schedule = Schedule::fixed;
    if (options.backend == "omp-balanced") {
        schedule = Schedule::balanced;
    } else if (options.backend == "omp-dynamic16384") {
        schedule = Schedule::coarse;
    } else if (options.backend == "omp-dynamic256") {
        schedule = Schedule::fine;
    } else if (options.backend == "omp-guided") {
        schedule = Schedule::guided;
    } else if (options.backend == "omp-dynamic1024") {
        schedule = Schedule::medium;
    } else if (options.backend == "omp-simd") {
        schedule = Schedule::fine_simd;
    }
    auto result = parallel_pagerank(graph, schedule, options.workers);
    if (result.threads != options.workers) {
        throw std::runtime_error("OpenMP did not create the requested team.");
    }
    return result;
}

Answer solve_distributed(const Options& options, const Distribution& dist) {
    if (options.kernel == Kernel::pr) {
        if (options.backend == "mpi-fused-hybrid") {
            return mpi_pagerank<true, true>(dist);
        }
        return options.backend.starts_with("mpi-fused") ? mpi_pagerank<true>(dist) : mpi_pagerank(dist);
    }
    if (options.kernel == Kernel::cc) {
        if (options.backend == "mpi-csr-jump") {
            return mpi_components<true>(dist);
        }
        return options.backend == "mpi-sparse" ? mpi_components_sparse(dist) : mpi_components(dist);
    }
    if (options.backend == "mpi-degree-hybrid") {
        return mpi_triangle_count<true>(dist, false);
    }
    return mpi_triangle_count(dist, options.backend == "mpi-adaptive");
}

void verify_and_print(const Options& options, const Input& input, const Answer& answer,
                      int trial, double total, double imbalance, std::uint64_t label_payload) {
    int iterations = 0;
    double residual = 0.0;
    std::uint64_t count = 0;
    if (options.kernel == Kernel::pr) {
        const auto& page = std::get<Result>(answer);
        residual = verify(input.outgoing, page, std::get<Result>(input.reference).ranks);
        iterations = page.iterations;
    } else if (options.kernel == Kernel::cc) {
        const auto& components = std::get<Components>(answer);
        if (components.labels != std::get<Components>(input.reference).labels) {
            throw std::runtime_error("Connected Components verification failed.");
        }
        for (std::size_t v = 0; v < components.labels.size(); ++v) {
            count += static_cast<std::size_t>(components.labels[v]) == v;
        }
        iterations = components.iterations;
    } else {
        count = std::get<std::uint64_t>(answer);
        if (count != std::get<std::uint64_t>(input.reference)) {
            throw std::runtime_error("Triangle Counting verification failed.");
        }
    }
    if (trial != 0) {
        std::cout << options.name << ',' << options.backend << ',' << options.workers << ','
                  << input.graph.out_degree.size() << ',' << input.graph.source.size() << ','
                  << trial << ',' << total << ',' << iterations << ',' << residual << ','
                  << count << ',' << imbalance << ',' << label_payload << '\n';
    }
}

void benchmark(const Options& options, bool distributed, int rank) {
    const auto input = rank == 0 ? load(options) : Input{};
    if (rank == 0) {
        std::cout << std::setprecision(12)
                  << "kernel,backend,workers,vertices,input_csr_edges,trial,total_ms,iterations,"
                     "residual,result_count,estimated_rank_work_max_over_mean,label_payload_ints\n";
    }
    for (int sample = 0; sample <= options.trials; ++sample) {
        Answer answer;
        double total = 0.0;
        double imbalance = 0.0;
        std::uint64_t label_payload = 0;
        if (distributed) {
            MPI_Barrier(MPI_COMM_WORLD);
            const double start = MPI_Wtime();
            Graph converted;
            const auto& graph = rank == 0 ? prepare(options, input.graph, converted) : input.graph;
            const auto dist = distribute(graph, rank, options.workers,
                                         options.backend.ends_with("-balanced"),
                                         options.kernel == Kernel::pr);
            answer = solve_distributed(options, dist);
            const double local_ms = (MPI_Wtime() - start) * 1000.0;
            MPI_Reduce(&local_ms, &total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (options.kernel == Kernel::pr) {
                const std::uint64_t work = dist.local.source.size() + dist.size();
                std::uint64_t max_work = 0;
                MPI_Reduce(&work, &max_work, 1, MPI_UINT64_T, MPI_MAX, 0, MPI_COMM_WORLD);
                if (rank == 0) {
                    imbalance = static_cast<double>(max_work) * options.workers
                        / (input.graph.source.size() + input.graph.out_degree.size());
                }
            } else if (options.kernel == Kernel::cc) {
                const auto payload = std::get<Components>(answer).label_payload_ints;
                MPI_Reduce(&payload, &label_payload, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
            }
        } else {
            const auto start = Clock::now();
            Graph converted;
            answer = solve_local(options, prepare(options, input.graph, converted));
            total = elapsed_ms(start);
        }
        if (rank == 0) {
            verify_and_print(options, input, answer, sample, total, imbalance, label_payload);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool mpi_active = false;
    int rank = 0;
    try {
        const auto options = parse(argc, argv);
        omp_set_dynamic(0);
        mpi_active = options.backend.starts_with("mpi");
        if (mpi_active) {
            if (options.backend.ends_with("-hybrid")) {
                int provided = MPI_THREAD_SINGLE;
                MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
                if (provided < MPI_THREAD_FUNNELED) {
                    throw std::runtime_error("Hybrid mode requires MPI_THREAD_FUNNELED.");
                }
            } else {
                MPI_Init(&argc, &argv);
            }
            int size = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm_size(MPI_COMM_WORLD, &size);
            if (size != options.workers) {
                throw std::runtime_error("WORKERS must match the number of MPI ranks launched.");
            }
        }
        benchmark(options, mpi_active, rank);
        if (mpi_active) {
            MPI_Finalize();
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Rank " << rank << ": " << error.what() << '\n';
        if (mpi_active) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        return 1;
    }
}
