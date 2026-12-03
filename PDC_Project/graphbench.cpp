#include "distributed.hpp"

#include <string>
#include <variant>

namespace {

using namespace noxans;

enum class Kernel { pr, cc, tc };
enum class Execution { serial, openmp, mpi };
enum class Variant {
    baseline, balanced, dynamic16384, dynamic256, dynamic1024, guided, simd,
    fused, fused_balanced, fused_hybrid, sparse, sparse_hybrid, adaptive, adaptive_hybrid,
    csr, jump, degree, degree_hybrid
};

struct Backend {
    std::string_view name;
    Execution execution;
    Variant variant = Variant::baseline;

    bool hybrid() const {
        return variant == Variant::fused_hybrid || variant == Variant::sparse_hybrid
            || variant == Variant::adaptive_hybrid || variant == Variant::degree_hybrid;
    }
};

constexpr Backend common_backends[] = {
    {"serial", Execution::serial}, {"omp", Execution::openmp}, {"mpi", Execution::mpi},
};
constexpr Backend pagerank_backends[] = {
    {"omp-balanced", Execution::openmp, Variant::balanced},
    {"omp-dynamic16384", Execution::openmp, Variant::dynamic16384},
    {"omp-dynamic256", Execution::openmp, Variant::dynamic256},
    {"omp-dynamic1024", Execution::openmp, Variant::dynamic1024},
    {"omp-guided", Execution::openmp, Variant::guided},
    {"omp-simd", Execution::openmp, Variant::simd},
    {"mpi-balanced", Execution::mpi, Variant::balanced},
    {"mpi-fused", Execution::mpi, Variant::fused},
    {"mpi-fused-balanced", Execution::mpi, Variant::fused_balanced},
    {"mpi-fused-hybrid", Execution::mpi, Variant::fused_hybrid},
};
constexpr Backend csr_backends[] = {
    {"serial-csr", Execution::serial, Variant::csr},
    {"omp-csr", Execution::openmp, Variant::csr},
    {"mpi-csr", Execution::mpi, Variant::csr},
};
constexpr Backend component_backends[] = {
    {"mpi-sparse", Execution::mpi, Variant::sparse},
    {"mpi-sparse-hybrid", Execution::mpi, Variant::sparse_hybrid},
    {"omp-csr-jump", Execution::openmp, Variant::jump},
    {"mpi-csr-jump", Execution::mpi, Variant::jump},
};
constexpr Backend triangle_backends[] = {
    {"omp-adaptive", Execution::openmp, Variant::adaptive},
    {"mpi-adaptive", Execution::mpi, Variant::adaptive},
    {"mpi-adaptive-hybrid", Execution::mpi, Variant::adaptive_hybrid},
    {"serial-degree", Execution::serial, Variant::degree},
    {"omp-degree", Execution::openmp, Variant::degree},
    {"mpi-degree", Execution::mpi, Variant::degree},
    {"mpi-degree-hybrid", Execution::mpi, Variant::degree_hybrid},
};

Backend select_backend(Kernel kernel, std::string_view name) {
    std::span<const Backend> additional;
    switch (kernel) {
        case Kernel::pr: additional = pagerank_backends; break;
        case Kernel::cc: additional = component_backends; break;
        case Kernel::tc: additional = triangle_backends; break;
    }
    const std::span<const Backend> csr = kernel == Kernel::pr
        ? std::span<const Backend>{} : std::span<const Backend>{csr_backends};
    const std::array groups{std::span<const Backend>{common_backends}, csr, additional};
    for (const auto group : groups) {
        for (const auto& backend : group) {
            if (backend.name == name) {
                return backend;
            }
        }
    }
    std::string supported = "Invalid backend for this kernel. Supported:";
    for (const auto group : groups) {
        for (const auto& backend : group) {
            supported += ' ';
            supported += backend.name;
        }
    }
    throw std::runtime_error(supported);
}

using Answer = std::variant<Result, Components, std::uint64_t>;

struct Options {
    Kernel kernel;
    std::string_view name;
    const char* path;
    Backend backend;
    int workers;
    int trials;
    double convergence_tolerance;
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
    if (argc < 5 || argc > 7) {
        throw std::runtime_error(
            "Usage: graphbench {pr|cc|tc} GRAPH BACKEND WORKERS [TRIALS [PR_TOLERANCE]]");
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
    const auto backend = select_backend(kernel, argv[3]);
    const int workers = positive_integer(argv[4]);
    const int max_threads = std::min(omp_get_num_procs(), omp_get_thread_limit());
    if (backend.execution == Execution::serial && workers != 1) {
        throw std::runtime_error("The serial backend uses one worker.");
    }
    if (backend.execution == Execution::openmp && workers > max_threads) {
        throw std::runtime_error("Requested OpenMP workers exceed the available limit.");
    }
    if (backend.hybrid() && max_threads < 2) {
        throw std::runtime_error("Hybrid modes require two OpenMP threads per rank.");
    }
    double convergence_tolerance = tolerance;
    if (argc == 7) {
        const std::string_view input = argv[6];
        const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(),
                                                  convergence_tolerance);
        if (kernel != Kernel::pr || error != std::errc{} || end != input.data() + input.size()
            || !(convergence_tolerance > 0.0 && convergence_tolerance <= 1e-4)) {
            throw std::runtime_error("PR_TOLERANCE is for PageRank only and must be in (0, 1e-4].");
        }
    }
    return {kernel, name, argv[2], backend, workers,
            argc >= 6 ? positive_integer(argv[5]) : 16, convergence_tolerance};
}

struct Input {
    Graph graph;
    Graph outgoing_for_verification;
    Answer reference;
};

// Load the graph and compute an independent reference before timing any trial.
Input load_input_and_reference(const Options& options) {
    Graph graph = read_file(options.path);
    if (options.kernel == Kernel::pr) {
        auto outgoing = outgoing_view(graph);
        auto reference = sequential_pagerank(graph, options.convergence_tolerance);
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

// Prepare the row layout the selected kernel needs for this trial.
const Graph& prepare_graph(const Options& options, const Graph& input, Graph& converted) {
    if (options.kernel == Kernel::pr) {
        return input;
    }
    const auto variant = options.backend.variant;
    const bool degree_order = variant == Variant::degree || variant == Variant::degree_hybrid;
    if (variant == Variant::csr || variant == Variant::jump || degree_order) {
        // On MPI runs, rank 0 prepares CSR before scattering its rows.
        const int threads = options.backend.execution == Execution::openmp ? options.workers : 1;
        auto merged = merge_undirected_rows(input, threads);
        converted = options.kernel == Kernel::tc
            ? oriented_rows(merged, degree_order, threads) : std::move(merged);
    } else {
        converted = undirected_view(input, options.kernel == Kernel::tc);
    }
    return converted;
}

Schedule pagerank_schedule(Variant variant) {
    switch (variant) {
        case Variant::balanced: return Schedule::balanced;
        case Variant::dynamic16384: return Schedule::coarse;
        case Variant::dynamic256: return Schedule::fine;
        case Variant::dynamic1024: return Schedule::medium;
        case Variant::guided: return Schedule::guided;
        case Variant::simd: return Schedule::fine_simd;
        default: return Schedule::fixed;
    }
}

Answer solve_local(const Options& options, const Graph& graph) {
    const bool parallel = options.backend.execution == Execution::openmp;
    const auto variant = options.backend.variant;
    if (options.kernel == Kernel::cc) {
        if (variant == Variant::jump) {
            return components<true>(graph, parallel, options.workers);
        }
        return components(graph, parallel, options.workers);
    }
    if (options.kernel == Kernel::tc) {
        return triangle_count(graph, parallel, options.workers, variant == Variant::adaptive);
    }
    if (!parallel) {
        return sequential_pagerank(graph, options.convergence_tolerance);
    }
    const auto schedule = pagerank_schedule(variant);
    auto result = parallel_pagerank(graph, schedule, options.workers, nullptr,
                                    options.convergence_tolerance);
    if (result.threads != options.workers) {
        throw std::runtime_error("OpenMP did not create the requested team.");
    }
    return result;
}

Answer solve_distributed(const Options& options, const Distribution& dist) {
    const auto variant = options.backend.variant;
    if (options.kernel == Kernel::pr) {
        if (variant == Variant::fused_hybrid) {
            return mpi_pagerank<true, true>(dist, options.convergence_tolerance);
        }
        if (variant == Variant::fused || variant == Variant::fused_balanced) {
            return mpi_pagerank<true>(dist, options.convergence_tolerance);
        }
        return mpi_pagerank(dist, options.convergence_tolerance);
    }
    if (options.kernel == Kernel::cc) {
        if (variant == Variant::jump) {
            return mpi_components<true>(dist);
        }
        if (variant == Variant::sparse_hybrid) {
            return mpi_components_sparse_hybrid(dist);
        }
        return variant == Variant::sparse ? mpi_components_sparse(dist) : mpi_components(dist);
    }
    if (variant == Variant::adaptive_hybrid) {
        // Team size follows OMP_NUM_THREADS.
        return mpi_triangle_count<true>(dist, true);
    }
    if (variant == Variant::degree_hybrid) {
        // Kept at the two threads per rank used in its archived results.
        return mpi_triangle_count<true>(dist, false, 2);
    }
    return mpi_triangle_count(dist, variant == Variant::adaptive);
}

struct Measurement {
    Answer answer;
    double total_ms = 0.0;
    double imbalance = 0.0;
    std::uint64_t label_payload = 0;
    double setup_ms = 0.0;
    double solve_ms = 0.0;
};

Measurement run_local_trial(const Options& options, const Graph& input) {
    Measurement result;
    const auto start = Clock::now();
    Graph converted;
    result.answer = solve_local(options, prepare_graph(options, input, converted));
    result.total_ms = elapsed_ms(start);
    return result;
}

Measurement run_mpi_trial(const Options& options, const Graph& input, int rank) {
    Measurement result;
    const bool pagerank = options.kernel == Kernel::pr;
    const auto variant = options.backend.variant;
    const bool balanced = variant == Variant::balanced || variant == Variant::fused_balanced;

    // Time preprocessing, distribution, and solving from the same starting point.
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    Graph converted;
    const auto& graph = rank == 0 ? prepare_graph(options, input, converted) : input;
    const auto dist = distribute(graph, rank, options.workers, balanced, pagerank);
    const double setup_end = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);
    const double solve_start = MPI_Wtime();
    result.answer = solve_distributed(options, dist);
    const double finish = MPI_Wtime();
    // The full interval includes the phase barrier. Neither phase timer does.
    const double local_times[] = {
        (finish - start) * 1000.0,
        (setup_end - start) * 1000.0,
        (finish - solve_start) * 1000.0,
    };
    double max_times[3]{};
    // The slowest rank determines when the distributed trial is finished.
    MPI_Reduce(local_times, max_times, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    result.total_ms = max_times[0];
    result.setup_ms = max_times[1];
    result.solve_ms = max_times[2];

    // These diagnostic reductions are outside the measured time.
    if (pagerank) {
        const std::uint64_t work = dist.local.source.size() + dist.size();
        std::uint64_t max_work = 0;
        MPI_Reduce(&work, &max_work, 1, MPI_UINT64_T, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            const auto total_work = input.source.size() + input.out_degree.size();
            result.imbalance = static_cast<double>(max_work) * options.workers / total_work;
        }
    } else if (options.kernel == Kernel::cc) {
        const auto payload = std::get<Components>(result.answer).label_payload_ints;
        MPI_Reduce(&payload, &result.label_payload, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    }
    return result;
}

void verify_and_print(const Options& options, const Input& input, const Measurement& measurement,
                      std::int64_t trial) {
    const auto& answer = measurement.answer;
    int iterations = 0;
    double residual = 0.0;
    std::uint64_t count = 0;
    if (options.kernel == Kernel::pr) {
        const auto& page = std::get<Result>(answer);
        residual = verify(input.outgoing_for_verification, page,
                          std::get<Result>(input.reference).ranks);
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
        std::cout << options.name << ',' << options.backend.name << ',' << options.workers << ','
                  << input.graph.out_degree.size() << ',' << input.graph.source.size() << ','
                  << trial << ',' << measurement.total_ms << ',' << iterations << ',' << residual << ','
                  << count << ',' << measurement.imbalance << ',' << measurement.label_payload << ',';
        if (options.backend.execution == Execution::mpi) {
            std::cout << measurement.setup_ms << ',' << measurement.solve_ms;
        } else {
            std::cout << ',';
        }
        std::cout << '\n';
    }
}

void benchmark(const Options& options, bool distributed, int rank) {
    // Rank 0 keeps the reference and verifies the result gathered by the solver.
    const auto input = rank == 0 ? load_input_and_reference(options) : Input{};
    if (rank == 0) {
        std::cout << std::setprecision(12)
                  << "kernel,backend,workers,vertices,input_csr_edges,trial,total_ms,iterations,"
                     "residual,result_count,estimated_rank_work_max_over_mean,label_payload_ints,"
                     "setup_ms,solve_ms\n";
    }
    // Trial zero is a warm-up. Verify it too, but only print the measured trials.
    for (std::int64_t sample = 0; sample <= options.trials; ++sample) {
        const auto measurement = distributed ? run_mpi_trial(options, input.graph, rank)
                                             : run_local_trial(options, input.graph);
        if (rank == 0) {
            verify_and_print(options, input, measurement, sample);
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
        mpi_active = options.backend.execution == Execution::mpi;
        if (mpi_active) {
            if (options.backend.hybrid()) {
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
