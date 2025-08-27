#include <cstdio>
#include <cuda_runtime.h>
#include "gpgraph/gpgraph.h"

// Create a simple weighted graph for SSSP testing
static void make_weighted_csr(vertex_t& V, edge_t& E,
                              edge_t row_host[], vertex_t col_host[], weight_t val_host[]) {
    V = 5;  // vertices 0..4
    E = 7;  // edges
    
    // Graph structure:
    // 0 --2--> 1 --3--> 2
    // |         |         |
    // 4         1         2
    // |         |         |
    // v         v         v
    // 4         3         4
    
    // CSR row offsets (length V+1):
    row_host[0] = 0; row_host[1] = 2; row_host[2] = 4; 
    row_host[3] = 5; row_host[4] = 6; row_host[5] = 7;
    
    // Column indices (length E):
    col_host[0] = 1; col_host[1] = 4;  // 0->1, 0->4
    col_host[2] = 2; col_host[3] = 3;  // 1->2, 1->3
    col_host[4] = 4;                    // 2->4
    col_host[5] = 2;                    // 3->2
    col_host[6] = 3;                    // 4->3
    
    // Edge weights (length E):
    val_host[0] = 2.0f; val_host[1] = 4.0f;  // 0->1:2, 0->4:4
    val_host[2] = 3.0f; val_host[3] = 1.0f;  // 1->2:3, 1->3:1
    val_host[4] = 2.0f;                       // 2->4:2
    val_host[5] = 1.0f;                       // 3->2:1
    val_host[6] = 3.0f;                       // 4->3:3
}

int main() {
    printf("Starting SSSP example...\n");
    
    if (gpInit() != GP_SUCCESS) {
        std::fprintf(stderr, "gpInit failed: %s\n", gpGetLastError());
        return 1;
    }
    printf("gpInit successful\n");

    vertex_t V; edge_t E;
    edge_t   row_h[6];
    vertex_t col_h[7];
    weight_t val_h[7];

    make_weighted_csr(V, E, row_h, col_h, val_h);
    printf("Created graph with %u vertices and %u edges\n", V, E);

    // Device arrays
    edge_t*   row_d = nullptr;
    vertex_t* col_d = nullptr;
    weight_t* val_d = nullptr;
    
    // Allocate device memory with error checking
    cudaError_t err;
    err = cudaMalloc(&row_d, (V+1) * sizeof(edge_t));
    if (err != cudaSuccess) {
        printf("cudaMalloc row_d failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    
    err = cudaMalloc(&col_d, E * sizeof(vertex_t));
    if (err != cudaSuccess) {
        printf("cudaMalloc col_d failed: %s\n", cudaGetErrorString(err));
        cudaFree(row_d);
        return 1;
    }
    
    err = cudaMalloc(&val_d, E * sizeof(weight_t));
    if (err != cudaSuccess) {
        printf("cudaMalloc val_d failed: %s\n", cudaGetErrorString(err));
        cudaFree(row_d);
        cudaFree(col_d);
        return 1;
    }
    
    printf("Device memory allocated successfully\n");
    
    // Copy data to device
    cudaMemcpy(row_d, row_h, (V+1) * sizeof(edge_t), cudaMemcpyHostToDevice);
    cudaMemcpy(col_d, col_h, E * sizeof(vertex_t), cudaMemcpyHostToDevice);
    cudaMemcpy(val_d, val_h, E * sizeof(weight_t), cudaMemcpyHostToDevice);
    printf("Data copied to device successfully\n");

    // Build graph handle
    CudaCSRGraph* G = nullptr;
    if (gpCreateGraphCSR(V, E, row_d, col_d, val_d, &G) != GP_SUCCESS) {
        std::fprintf(stderr, "gpCreateGraphCSR failed: %s\n", gpGetLastError());
        cudaFree(row_d);
        cudaFree(col_d);
        cudaFree(val_d);
        return 1;
    }
    printf("Graph created successfully\n");

    // Output buffers
    weight_t* dist_delta = nullptr;
    weight_t* dist_dijkstra = nullptr;
    vertex_t* parent_delta = nullptr;
    vertex_t* parent_dijkstra = nullptr;
    
    // Allocate output buffers with error checking
    err = cudaMalloc(&dist_delta, V * sizeof(weight_t));
    if (err != cudaSuccess) {
        printf("cudaMalloc dist_delta failed: %s\n", cudaGetErrorString(err));
        gpDestroyGraph(G);
        cudaFree(row_d);
        cudaFree(col_d);
        cudaFree(val_d);
        return 1;
    }
    
    err = cudaMalloc(&dist_dijkstra, V * sizeof(weight_t));
    if (err != cudaSuccess) {
        printf("cudaMalloc dist_dijkstra failed: %s\n", cudaGetErrorString(err));
        cudaFree(dist_delta);
        gpDestroyGraph(G);
        cudaFree(row_d);
        cudaFree(col_d);
        cudaFree(val_d);
        return 1;
    }
    
    err = cudaMalloc(&parent_delta, V * sizeof(vertex_t));
    if (err != cudaSuccess) {
        printf("cudaMalloc parent_delta failed: %s\n", cudaGetErrorString(err));
        cudaFree(dist_delta);
        cudaFree(dist_dijkstra);
        gpDestroyGraph(G);
        cudaFree(row_d);
        cudaFree(col_d);
        cudaFree(val_d);
        return 1;
    }
    
    err = cudaMalloc(&parent_dijkstra, V * sizeof(vertex_t));
    if (err != cudaSuccess) {
        printf("cudaMalloc parent_dijkstra failed: %s\n", cudaGetErrorString(err));
        cudaFree(dist_delta);
        cudaFree(dist_dijkstra);
        cudaFree(parent_delta);
        gpDestroyGraph(G);
        cudaFree(row_d);
        cudaFree(col_d);
        cudaFree(val_d);
        return 1;
    }
    
    printf("Output buffers allocated successfully\n");

    // Run SSSP algorithms from source 0
    printf("Running SSSP algorithms from source vertex 0...\n\n");
    
    // Test Bellman-Ford (gpSSSPDelta)
    printf("Calling gpSSSPDelta...\n");
    if (gpSSSPDelta(G, /*source=*/0, /*delta=*/0.1f, dist_delta, parent_delta) != GP_SUCCESS) {
        std::fprintf(stderr, "gpSSSPDelta failed: %s\n", gpGetLastError());
        printf("gpSSSPDelta failed: %s\n", gpGetLastError());
        // Cleanup and return
        cudaFree(dist_delta);
        cudaFree(dist_dijkstra);
        cudaFree(parent_delta);
        cudaFree(parent_dijkstra);
        gpDestroyGraph(G);
        cudaFree(row_d);
        cudaFree(col_d);
        cudaFree(val_d);
        return 1;
    }
    printf("gpSSSPDelta completed successfully\n");

    // Test Dijkstra's algorithm
    printf("Calling gpSSSPDijkstra...\n");
    if (gpSSSPDijkstra(G, /*source=*/0, dist_dijkstra, parent_dijkstra) != GP_SUCCESS) {
        std::fprintf(stderr, "gpSSSPDijkstra failed: %s\n", gpGetLastError());
        printf("gpSSSPDijkstra failed: %s\n", gpGetLastError());
        // Cleanup and return
        cudaFree(dist_delta);
        cudaFree(dist_dijkstra);
        cudaFree(parent_delta);
        cudaFree(parent_dijkstra);
        gpDestroyGraph(G);
        cudaFree(row_d);
        cudaFree(col_d);
        cudaFree(val_d);
        return 1;
    }
    printf("gpSSSPDijkstra completed successfully\n");

    printf("Both algorithms completed successfully!\n");

    // Copy results back
    weight_t dist_h_delta[5];
    weight_t dist_h_dijkstra[5];
    vertex_t parent_h_delta[5];
    vertex_t parent_h_dijkstra[5];
    
    cudaMemcpy(dist_h_delta, dist_delta, V * sizeof(weight_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(dist_h_dijkstra, dist_dijkstra, V * sizeof(weight_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(parent_h_delta, parent_delta, V * sizeof(vertex_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(parent_h_dijkstra, parent_dijkstra, V * sizeof(vertex_t), cudaMemcpyDeviceToHost);

    // Print results
    printf("Shortest Path Results from vertex 0:\n");
    printf("Vertex | Distance (Bellman-Ford) | Distance (Dijkstra) | Parent (BF) | Parent (Dijkstra)\n");
    printf("-------|-------------------------|---------------------|-------------|------------------\n");
    
    for (vertex_t v = 0; v < V; ++v) {
        printf("  %u    |         %6.2f         |        %6.2f        |     %u      |        %u\n", 
               v, dist_h_delta[v], dist_h_dijkstra[v], parent_h_delta[v], parent_h_dijkstra[v]);
    }
    
    printf("\nExpected shortest paths:\n");
    printf("0->0: 0.00 (source)\n");
    printf("0->1: 2.00 (direct edge)\n");
    printf("0->2: 5.00 (0->1->2)\n");
    printf("0->3: 3.00 (0->1->3)\n");
    printf("0->4: 4.00 (direct edge)\n");

    // Cleanup
    printf("Cleaning up...\n");
    gpDestroyGraph(G);
    cudaFree(dist_delta);
    cudaFree(dist_dijkstra);
    cudaFree(parent_delta);
    cudaFree(parent_dijkstra);
    cudaFree(row_d);
    cudaFree(col_d);
    cudaFree(val_d);
    gpFinalize();
    
    printf("SSSP example completed successfully!\n");
    return 0;
}