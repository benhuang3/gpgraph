#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "gpgraph/gpgraph.h"

namespace py = pybind11;

PYBIND11_MODULE(gpgraph_python, m) {
    m.doc() = "Python bindings for gpgraph library";
    
    // Expose the main types
    py::class_<CudaCSRGraph>(m, "CudaCSRGraph")
        .doc() = "CUDA CSR Graph representation";
    
    // Expose functions
    m.def("gp_init", &gpInit, "Initialize the gpgraph library");
    m.def("gp_finalize", &gpFinalize, "Finalize the gpgraph library");
    m.def("gp_create_graph_csr", &gpCreateGraphCSR, "Create a CSR graph");
    m.def("gp_destroy_graph", &gpDestroyGraph, "Destroy a graph");
    m.def("gp_bfs", &gpBFS, "Run BFS algorithm");
    m.def("gp_sssp_delta", &gpSSSPDelta, "Run SSSP algorithm (Bellman-Ford)");
    m.def("gp_sssp_dijkstra", &gpSSSPDijkstra, "Run SSSP algorithm (Dijkstra)");
    m.def("gp_get_last_error", &gpGetLastError, "Get last error message");
}