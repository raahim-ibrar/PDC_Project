cmake_minimum_required(VERSION 3.20)
project(NoxansGAP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

add_executable(PDC_Project PDC_Project/main.cpp)
target_link_libraries(PDC_Project PRIVATE OpenMP::OpenMP_CXX)

add_executable(graphbench PDC_Project/graphbench.cpp)
target_link_libraries(graphbench PRIVATE OpenMP::OpenMP_CXX MPI::MPI_CXX)
