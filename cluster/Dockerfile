FROM ubuntu:24.04

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake libopenmpi-dev openmpi-bin openssh-client openssh-server \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*

RUN useradd --create-home --shell /bin/bash mpi && usermod --password '*' mpi
WORKDIR /opt/noxans
COPY cluster/smoke.cpp cluster/cluster-node.sh cluster/run-mpi ./
RUN mpicxx -std=c++20 -O2 smoke.cpp -o smoke \
    && chmod 755 cluster-node.sh run-mpi

COPY CMakeLists.txt ./source/
COPY PDC_Project/*.cpp PDC_Project/*.hpp ./source/PDC_Project/
RUN cmake -S source -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --parallel 2 \
    && install -m 755 build/graphbench build/PDC_Project /opt/noxans/ \
    && rm -rf build source

ENTRYPOINT ["/opt/noxans/cluster-node.sh"]
