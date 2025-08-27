cmake_minimum_required(VERSION 3.22)

project(gpgraph LANGUAGES CXX CUDA)

# ---- Language standards ----
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ---- MSVC / CUDA runtime coherence (Windows) ----
# Use the DLL CRT (/MD, /MDd) consistently to avoid LNK4098 conflicts.
if (MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
  # CUDA runtime: "Shared" pairs with /MD; "Static" pairs with /MT.
  set(CMAKE_CUDA_RUNTIME_LIBRARY "Shared")
endif()

# ---- CUDA architectures (adjust to your GPU) ----
# Using common architectures; users can override this
if (NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
endif()

# ---- Library target ----
add_library(gpgraph STATIC
  src/core/graph.cu
  src/algorithms/bfs.cu
  src/algorithms/sssp.cu
  src/api/gpgraph_api.cpp
)

target_include_directories(gpgraph
  PUBLIC ${CMAKE_SOURCE_DIR}/include
)

# Link CUDA runtime explicitly
find_package(CUDAToolkit REQUIRED)
target_link_libraries(gpgraph PRIVATE CUDA::cudart)

# ---- Example executables ----
add_executable(example_bfs examples/example_bfs.cu)
target_link_libraries(example_bfs PRIVATE gpgraph CUDA::cudart)

add_executable(example_sssp examples/example_sssp.cu)
target_link_libraries(example_sssp PRIVATE gpgraph CUDA::cudart)

# ---- Optional Python bindings ----
option(BUILD_PYTHON_BINDINGS "Build Python bindings" OFF)

if(BUILD_PYTHON_BINDINGS)
    # Find Python
    find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
    
    # Find pybind11
    find_package(pybind11 CONFIG QUIET)
    if(pybind11_FOUND)
        message(STATUS "pybind11 found, building Python module")
        
        if(EXISTS "${CMAKE_SOURCE_DIR}/python/gpgraph_pybind.cpp")
            pybind11_add_module(gpgraph_python python/gpgraph_pybind.cpp)
            target_include_directories(gpgraph_python PRIVATE ${CMAKE_SOURCE_DIR}/include)
            target_link_libraries(gpgraph_python PRIVATE gpgraph CUDA::cudart CUDA::cudadevrt)
        else()
            message(WARNING "Python source file not found, skipping Python module")
        endif()
    else()
        message(STATUS "pybind11 not found, install with: pip install pybind11")
    endif()
endif()