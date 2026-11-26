#include <array>
#include <iostream>
#include <mpi.h>
#include <set>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::array<char, MPI_MAX_PROCESSOR_NAME> hostname{};
    int length = 0;
    MPI_Get_processor_name(hostname.data(), &length);
    std::vector<char> hostnames(rank == 0 ? size * hostname.size() : 0);
    MPI_Gather(hostname.data(), hostname.size(), MPI_CHAR, hostnames.data(),
               hostname.size(), MPI_CHAR, 0, MPI_COMM_WORLD);

    const int value = rank + 1;
    int sum = 0;
    MPI_Allreduce(&value, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    int success = 0;
    if (rank == 0) {
        std::set<std::string> distinct;
        for (int i = 0; i < size; ++i) {
            const std::string host(hostnames.data() + i * hostname.size());
            distinct.insert(host);
            std::cout << "rank " << i << " of " << size << " on " << host << '\n';
        }
        success = distinct.size() == static_cast<std::size_t>(size)
            && sum == size * (size + 1) / 2;
        std::cout << "MPI_Allreduce sum = " << sum
                  << (success ? " (PASS)\n" : " (FAIL)\n");
    }
    MPI_Bcast(&success, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return success ? 0 : 1;
}
