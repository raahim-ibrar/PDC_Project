// Lightweight PMPI profiler for graphbench, in the style of mpiP.
//
// Build: mpicxx -std=c++20 -O2 -shared -fPIC scripts/mpi_profile.cpp -o libmpiprofile.so
// Use:   run-mpi 4 env LD_PRELOAD=/path/libmpiprofile.so ... graphbench ...
//
// It wraps the MPI calls graphbench makes and records, per rank, the time spent
// in each call and the bytes that rank received from other ranks. Calls are
// assigned to a phase using graphbench's trial structure (run_mpi_trial):
//   barrier 1 -> setup (conversion and distribution), barrier 2 -> solve,
//   the first MPI_Reduce after the solve (the phase timers) -> other.
// Verification and diagnostics therefore land in "other". Everything from graphbench's
// first barrier until its third (the verified warm-up trial, including MPI's first-contact
// TCP connections) lands in "warmup", so the other phases cover exactly the printed trials.
// For PageRank and Components,
// which make no MPI_Reduce while solving, the timer reduction itself is recorded under
// "solve"; scripts/analyze_mpi_profile.py moves it to "other". At MPI_Finalize,
// rank 0 gathers every rank's counters and prints them to stderr as CSV lines
// starting with "mpiprof,".
#include <mpi.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

enum Call { allgatherv, alltoall, alltoallv, allreduce, bcast, scatterv, gatherv, reduce, barrier, calls };
const char* call_names[calls] = {"Allgatherv", "Alltoall", "Alltoallv", "Allreduce", "Bcast",
                                 "Scatterv", "Gatherv", "Reduce", "Barrier"};
enum Phase { other, setup, solve, warmup, phases };
const char* phase_names[phases] = {"other", "setup", "solve", "warmup"};

struct Counter {
    double count = 0, seconds = 0, bytes = 0;
};
std::array<std::array<Counter, calls>, phases> counters{};
Phase phase = other;
long barriers = 0;

int type_size(MPI_Datatype type) {
    int size = 0;
    PMPI_Type_size(type, &size);
    return size;
}

int my_rank() {
    int rank = 0;
    PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
}

int ranks() {
    int size = 1;
    PMPI_Comm_size(MPI_COMM_WORLD, &size);
    return size;
}

// Sum of the counts received from the other ranks.
double others(const int* counts) {
    const int me = my_rank();
    double total = 0;
    for (int r = 0; r < ranks(); ++r) {
        if (r != me) total += counts[r];
    }
    return total;
}

struct Timed {
    Call call;
    Phase at;
    double start = PMPI_Wtime();
    double bytes;
    Timed(Call c, double b) : call(c), at(barriers >= 1 && barriers < 3 ? warmup : phase), bytes(b) {}
    ~Timed() {
        auto& counter = counters[at][call];
        counter.count += 1;
        counter.seconds += PMPI_Wtime() - start;
        counter.bytes += bytes;
    }
};

}  // namespace

extern "C" {

int MPI_Barrier(MPI_Comm comm) {
    Timed timed(barrier, 0);
    const int result = PMPI_Barrier(comm);
    ++barriers;
    // Odd barriers open a trial's setup phase; even ones open its solve phase.
    phase = barriers % 2 ? setup : solve;
    return result;
}

int MPI_Allgatherv(const void* send, int send_count, MPI_Datatype send_type, void* receive,
                   const int receive_counts[], const int displacements[], MPI_Datatype receive_type,
                   MPI_Comm comm) {
    Timed timed(allgatherv, others(receive_counts) * type_size(receive_type));
    return PMPI_Allgatherv(send, send_count, send_type, receive, receive_counts, displacements,
                           receive_type, comm);
}

int MPI_Alltoall(const void* send, int send_count, MPI_Datatype send_type, void* receive,
                 int receive_count, MPI_Datatype receive_type, MPI_Comm comm) {
    Timed timed(alltoall, double(ranks() - 1) * receive_count * type_size(receive_type));
    return PMPI_Alltoall(send, send_count, send_type, receive, receive_count, receive_type, comm);
}

int MPI_Alltoallv(const void* send, const int send_counts[], const int send_displacements[],
                  MPI_Datatype send_type, void* receive, const int receive_counts[],
                  const int receive_displacements[], MPI_Datatype receive_type, MPI_Comm comm) {
    Timed timed(alltoallv, others(receive_counts) * type_size(receive_type));
    return PMPI_Alltoallv(send, send_counts, send_displacements, send_type, receive, receive_counts,
                          receive_displacements, receive_type, comm);
}

int MPI_Allreduce(const void* send, void* receive, int count, MPI_Datatype type, MPI_Op op,
                  MPI_Comm comm) {
    Timed timed(allreduce, double(count) * type_size(type));
    return PMPI_Allreduce(send, receive, count, type, op, comm);
}

int MPI_Bcast(void* buffer, int count, MPI_Datatype type, int root, MPI_Comm comm) {
    Timed timed(bcast, my_rank() == root ? 0.0 : double(count) * type_size(type));
    return PMPI_Bcast(buffer, count, type, root, comm);
}

int MPI_Scatterv(const void* send, const int send_counts[], const int displacements[],
                 MPI_Datatype send_type, void* receive, int receive_count, MPI_Datatype receive_type,
                 int root, MPI_Comm comm) {
    Timed timed(scatterv, my_rank() == root ? 0.0 : double(receive_count) * type_size(receive_type));
    return PMPI_Scatterv(send, send_counts, displacements, send_type, receive, receive_count,
                         receive_type, root, comm);
}

int MPI_Gatherv(const void* send, int send_count, MPI_Datatype send_type, void* receive,
                const int receive_counts[], const int displacements[], MPI_Datatype receive_type,
                int root, MPI_Comm comm) {
    Timed timed(gatherv, my_rank() == root ? others(receive_counts) * type_size(receive_type) : 0.0);
    return PMPI_Gatherv(send, send_count, send_type, receive, receive_counts, displacements,
                        receive_type, root, comm);
}

int MPI_Reduce(const void* send, void* receive, int count, MPI_Datatype type, MPI_Op op, int root,
               MPI_Comm comm) {
    Timed timed(reduce, my_rank() == root ? double(ranks() - 1) * count * type_size(type) : 0.0);
    const int result = PMPI_Reduce(send, receive, count, type, op, root, comm);
    // The phase timers are the first reduction after the solve.
    phase = other;
    return result;
}

int MPI_Finalize() {
    const int size = ranks(), rank = my_rank();
    std::vector<double> local;
    for (int p = 0; p < phases; ++p)
        for (int c = 0; c < calls; ++c)
            local.insert(local.end(), {counters[p][c].count, counters[p][c].seconds, counters[p][c].bytes});
    std::vector<double> all(rank == 0 ? local.size() * size : 0);
    PMPI_Gather(local.data(), int(local.size()), MPI_DOUBLE, all.data(), int(local.size()), MPI_DOUBLE, 0,
                MPI_COMM_WORLD);
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            const double* values = all.data() + r * local.size();
            for (int p = 0; p < phases; ++p)
                for (int c = 0; c < calls; ++c) {
                    const double* v = values + 3 * (p * calls + c);
                    if (v[0] > 0)
                        std::fprintf(stderr, "mpiprof,%d,%s,%s,%.0f,%.6f,%.0f\n", r, phase_names[p],
                                     call_names[c], v[0], v[1] * 1000.0, v[2]);
                }
        }
        std::fflush(stderr);
    }
    return PMPI_Finalize();
}

}  // extern "C"
