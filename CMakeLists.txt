cmake_minimum_required(VERSION 3.15)
project(BoxBlurOptimization LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -fopenmp")

find_package(OpenMP REQUIRED)
find_package(benchmark REQUIRED)

add_library(boxblur STATIC src/boxblur.cpp)
target_include_directories(boxblur PUBLIC include)
target_link_libraries(boxblur OpenMP::OpenMP_CXX)

add_executable(boxblur_bench bench/main.cpp)
target_link_libraries(boxblur_bench
    PRIVATE
    boxblur
    benchmark::benchmark
    OpenMP::OpenMP_CXX
)

add_executable(boxblur_test test/test_correctness.cpp)
target_link_libraries(boxblur_test
    PRIVATE
    boxblur
    OpenMP::OpenMP_CXX
)
