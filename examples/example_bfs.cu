#include <cstdio>
#include <cuda_runtime.h>
#include "gpgraph/gpgraph.h"

// Tiny 5-vertex graph (0-1-2-3, and 0->4) in CSR
// row[v]..row[v+1]-1 indexes into col[]
static void make_host_csr(vertex_t& V, edge_t& E,
                          edge_t row_host[], vertex_t col_host[]) {
    V = 5;  // vertices 0..4
    // adjacency:
    // 0: 1,4
    // 1: 2
    // 2: 3
    // 3: (none)
    // 4: (none)
    // CSR row offsets (length V+1):
    // row[0]=0, row[1]=2, row[2]=3, row[3]=4, row[4]=4, row[5]=4
    row_host[0]=0; row_host[1]=2; row_host[2]=3; row_host[3]=4; row_host[4]=4; row_host[5]=4;
    // col (length E=4): [1,4, 2, 3]
    col_host[0]=1; col_host[1]=4; col_host[2]=2; col_host[3]=3;
    E = 4;
}

int main() {
    if (gpInit() != GP_SUCCESS) {
        std::fprintf(stderr, "gpInit failed: %s\n", gpGetLastError());
        return 1;
    }

    vertex_t V; edge_t E;
    edge_t   row_h[6];
    vertex_t col_h[4];

    make_host_csr(V, E, row_h, col_h);

    // Device CSR
    edge_t*   row_d = nullptr;
    vertex_t* col_d = nullptr;
    cudaMalloc(&row_d, (V+1) * sizeof(edge_t));
    cudaMalloc(&col_d,  E     * sizeof(vertex_t));
    cudaMemcpy(row_d, row_h, (V+1) * sizeof(edge_t), cudaMemcpyHostToDevice);
    cudaMemcpy(col_d, col_h, E     * sizeof(vertex_t), cudaMemcpyHostToDevice);

    // Build graph handle
    CudaCSRGraph* G = nullptr;
    if (gpCreateGraphCSR(V, E, row_d, col_d, /*val=*/nullptr, &G) != GP_SUCCESS) {
        std::fprintf(stderr, "gpCreateGraphCSR failed: %s\n", gpGetLastError());
        return 1;
    }

    // Output buffers
    int* depth_d = nullptr;
    vertex_t* parent_d = nullptr;
    cudaMalloc(&depth_d,  V * sizeof(int));
    cudaMalloc(&parent_d, V * sizeof(vertex_t));

    // Run BFS from source 0
    if (gpBFS(G, /*source=*/0,
              /*return_parent=*/1, parent_d,
              /*return_depth=*/1,  depth_d) != GP_SUCCESS) {
        std::fprintf(stderr, "gpBFS failed: %s\n", gpGetLastError());
        return 1;
    }

    // Copy results back
    int depth_h[5];
    vertex_t parent_h[5];
    cudaMemcpy(depth_h,  depth_d,  V * sizeof(int),       cudaMemcpyDeviceToHost);
    cudaMemcpy(parent_h, parent_d, V * sizeof(vertex_t),  cudaMemcpyDeviceToHost);

    // Print
    std::printf("Depths:\n");
    for (vertex_t v = 0; v < V; ++v) std::printf("  v=%u  depth=%d\n", v, depth_h[v]);

    std::printf("Parents:\n");
    for (vertex_t v = 0; v < V; ++v) std::printf("  v=%u  parent=%u\n", v, parent_h[v]);

    // Cleanup
    gpDestroyGraph(G);
    cudaFree(depth_d);
    cudaFree(parent_d);
    cudaFree(row_d);
    cudaFree(col_d);
    gpFinalize();
    return 0;
}
