// src/algorithms/sssp.cu
#include "gpgraph/gpgraph.h"
#include <cuda_runtime.h>

// CUDA error checking macro
#define cudaCheck(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d - %s: %s\n", \
                __FILE__, __LINE__, #call, cudaGetErrorString(err)); \
        return GP_ERR_CUDA; \
    } \
} while(0)

// Internal impl mirrors the one in graph.cu
struct CudaCSRGraphImpl {
    vertex_t  V;
    edge_t    E;
    const edge_t*    row;
    const vertex_t*  col;
    const weight_t*  val;
};
using Impl = CudaCSRGraphImpl;

// Simple Bellman-Ford relaxation kernel
__global__ void bellman_ford_kernel(const edge_t* __restrict__ row,
                                   const vertex_t* __restrict__ col,
                                   const weight_t* __restrict__ val,
                                   weight_t* __restrict__ distance,
                                   vertex_t* __restrict__ parent,
                                   vertex_t V,
                                   int* __restrict__ changed) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < V) {
        vertex_t u = tid;
        edge_t begin = row[u];
        edge_t end = row[u + 1];
        
        for (edge_t e = begin; e < end; ++e) {
            vertex_t v = col[e];
            weight_t weight = val ? val[e] : 1.0f;
            
            if (distance[u] + weight < distance[v]) {
                distance[v] = distance[u] + weight;
                if (parent) parent[v] = u;
                atomicExch(changed, 1);
            }
        }
    }
}

// Dijkstra's algorithm - find minimum distance vertex kernel
__global__ void dijkstra_find_min_kernel(const weight_t* __restrict__ distance,
                                        const int* __restrict__ visited,
                                        vertex_t V,
                                        weight_t* __restrict__ min_dist,
                                        vertex_t* __restrict__ min_vertex) {
    __shared__ weight_t shared_min_dist[256];
    __shared__ vertex_t shared_min_vertex[256];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Use a large constant instead of std::numeric_limits::infinity()
    const weight_t infinity = 1e30f;
    weight_t local_min_dist = infinity;
    vertex_t local_min_vertex = V;
    
    // Find local minimum
    for (int i = gid; i < V; i += gridDim.x * blockDim.x) {
        if (!visited[i] && distance[i] < local_min_dist) {
            local_min_dist = distance[i];
            local_min_vertex = i;
        }
    }
    
    shared_min_dist[tid] = local_min_dist;
    shared_min_vertex[tid] = local_min_vertex;
    __syncthreads();
    
    // Reduction to find block minimum
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (shared_min_dist[tid + stride] < shared_min_dist[tid]) {
                shared_min_dist[tid] = shared_min_dist[tid + stride];
                shared_min_vertex[tid] = shared_min_vertex[tid + stride];
            }
        }
        __syncthreads();
    }
    
    // Write block result
    if (tid == 0) {
        atomicMin((unsigned long long*)min_dist, (unsigned long long)shared_min_dist[0]);
        if (shared_min_dist[0] == *min_dist) {
            *min_vertex = shared_min_vertex[0];
        }
    }
}

// Dijkstra's algorithm - relax edges from a vertex
__global__ void dijkstra_relax_kernel(const edge_t* __restrict__ row,
                                     const vertex_t* __restrict__ col,
                                     const weight_t* __restrict__ val,
                                     const vertex_t u,
                                     weight_t* __restrict__ distance,
                                     vertex_t* __restrict__ parent) {
    edge_t e = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (e >= row[u] && e < row[u + 1]) {
        vertex_t v = col[e];
        weight_t weight = val ? val[e] : 1.0f;
        weight_t new_dist = distance[u] + weight;
        
        if (new_dist < distance[v]) {
            distance[v] = new_dist;
            if (parent) parent[v] = u;
        }
    }
}

// Host utility for CUDA error handling
static inline bool ok(cudaError_t e) { return e == cudaSuccess; }

// Public API implementation
extern "C"
gpStatus gpSSSPDelta(const CudaCSRGraph* g,
                     vertex_t source,
                     weight_t delta,
                     weight_t* dist_out,
                     vertex_t* parent_or_null) {
    if (!g || !dist_out) return GP_ERR_BAD_INPUT;
    
    const Impl* impl = reinterpret_cast<const Impl*>(g);
    const vertex_t V = impl->V;
    
    if (V == 0) return GP_ERR_BAD_INPUT;
    if (source >= V) return GP_ERR_BAD_INPUT;
    
    // Allocate device arrays
    weight_t* d_distance = nullptr;
    vertex_t* d_parent = nullptr;
    int* d_changed = nullptr;
    
    if (!ok(cudaMalloc(&d_distance, sizeof(weight_t) * V)) ||
        !ok(cudaMalloc(&d_changed, sizeof(int)))) {
        if (d_distance) cudaFree(d_distance);
        if (d_changed) cudaFree(d_changed);
        return GP_ERR_CUDA;
    }
    
    if (parent_or_null) {
        if (!ok(cudaMalloc(&d_parent, sizeof(vertex_t) * V))) {
            cudaFree(d_distance);
            cudaFree(d_changed);
            return GP_ERR_CUDA;
        }
    }
    
    // Initialize distances to large value
    const weight_t large_value = 1e6f;
    for (int i = 0; i < V; ++i) {
        if (!ok(cudaMemcpy(d_distance + i, &large_value, sizeof(weight_t), cudaMemcpyHostToDevice))) {
            cudaFree(d_distance);
            cudaFree(d_changed);
            if (d_parent) cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
    }
    
    // Set source distance to 0
    weight_t zero = 0.0f;
    if (!ok(cudaMemcpy(d_distance + source, &zero, sizeof(weight_t), cudaMemcpyHostToDevice))) {
        cudaFree(d_distance);
        cudaFree(d_changed);
        if (d_parent) cudaFree(d_parent);
        return GP_ERR_CUDA;
    }
    
    // Initialize parent array if requested
    if (d_parent) {
        const vertex_t sentinel = 0xFFFFFFFF;
        for (int i = 0; i < V; ++i) {
            if (!ok(cudaMemcpy(d_parent + i, &sentinel, sizeof(vertex_t), cudaMemcpyHostToDevice))) {
                cudaFree(d_distance);
                cudaFree(d_changed);
                cudaFree(d_parent);
                return GP_ERR_CUDA;
            }
        }
        // Set source parent to itself
        if (!ok(cudaMemcpy(d_parent + source, &source, sizeof(vertex_t), cudaMemcpyHostToDevice))) {
            cudaFree(d_distance);
            cudaFree(d_changed);
            cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
    }
    
    // Bellman-Ford algorithm
    const int max_iterations = V - 1;
    const int TPB = 256;
    int blocks = (V + TPB - 1) / TPB;
    if (blocks <= 0) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        // Reset changed flag
        if (!ok(cudaMemset(d_changed, 0, sizeof(int)))) {
            cudaFree(d_distance);
            cudaFree(d_changed);
            if (d_parent) cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
        
        // Relax all edges
        bellman_ford_kernel<<<blocks, TPB>>>(impl->row, impl->col, impl->val,
                                             d_distance, d_parent, V, d_changed);
        
        if (!ok(cudaGetLastError()) || !ok(cudaDeviceSynchronize())) {
            cudaFree(d_distance);
            cudaFree(d_changed);
            if (d_parent) cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
        
        // Check if any distances changed
        int changed = 0;
        if (!ok(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost))) {
            cudaFree(d_distance);
            cudaFree(d_changed);
            if (d_parent) cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
        
        // If no changes, we can stop early
        if (!changed) break;
    }
    
    // Copy final distances to output
    if (!ok(cudaMemcpy(dist_out, d_distance, sizeof(weight_t) * V, cudaMemcpyDeviceToHost))) {
        cudaFree(d_distance);
        cudaFree(d_changed);
        if (d_parent) cudaFree(d_parent);
        return GP_ERR_CUDA;
    }
    
    // Copy parent array if requested
    if (parent_or_null && d_parent) {
        if (!ok(cudaMemcpy(parent_or_null, d_parent, sizeof(vertex_t) * V, cudaMemcpyDeviceToHost))) {
            cudaFree(d_distance);
            cudaFree(d_changed);
            cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
    }
    
    // Cleanup
    cudaFree(d_distance);
    cudaFree(d_changed);
    if (d_parent) cudaFree(d_parent);
    
    return GP_SUCCESS;
}

// Proper Dijkstra's algorithm implementation
extern "C"
gpStatus gpSSSPDijkstra(const CudaCSRGraph* g,
                        vertex_t source,
                        weight_t* dist_out,
                        vertex_t* parent_or_null) {
    if (!g || !dist_out) return GP_ERR_BAD_INPUT;
    
    const Impl* impl = reinterpret_cast<const Impl*>(g);
    const vertex_t V = impl->V;
    
    if (V == 0) return GP_ERR_BAD_INPUT;
    if (source >= V) return GP_ERR_BAD_INPUT;
    
    // Allocate arrays
    weight_t* d_distance = nullptr;
    vertex_t* d_parent = nullptr;
    int* d_visited = nullptr;
    weight_t* d_min_dist = nullptr;
    vertex_t* d_min_vertex = nullptr;
    
    if (!ok(cudaMalloc(&d_distance, sizeof(weight_t) * V)) ||
        !ok(cudaMalloc(&d_visited, sizeof(int) * V)) ||
        !ok(cudaMalloc(&d_min_dist, sizeof(weight_t))) ||
        !ok(cudaMalloc(&d_min_vertex, sizeof(vertex_t)))) {
        if (d_distance) cudaFree(d_distance);
        if (d_visited) cudaFree(d_visited);
        if (d_min_dist) cudaFree(d_min_dist);
        if (d_min_vertex) cudaFree(d_min_vertex);
        return GP_ERR_CUDA;
    }
    
    if (parent_or_null) {
        if (!ok(cudaMalloc(&d_parent, sizeof(vertex_t) * V))) {
            cudaFree(d_distance);
            cudaFree(d_visited);
            cudaFree(d_min_dist);
            cudaFree(d_min_vertex);
            return GP_ERR_CUDA;
        }
    }
    
    // Initialize distances to infinity and visited to false
    const weight_t infinity = 1e30f;
    for (int i = 0; i < V; ++i) {
        if (!ok(cudaMemcpy(d_distance + i, &infinity, sizeof(weight_t), cudaMemcpyHostToDevice)) ||
            !ok(cudaMemset(d_visited + i, 0, sizeof(int)))) {
            cudaFree(d_distance);
            cudaFree(d_visited);
            cudaFree(d_min_dist);
            cudaFree(d_min_vertex);
            if (d_parent) cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
    }
    
    // Set source distance to 0
    weight_t zero = 0.0f;
    if (!ok(cudaMemcpy(d_distance + source, &zero, sizeof(weight_t), cudaMemcpyHostToDevice))) {
        cudaFree(d_distance);
        cudaFree(d_visited);
        cudaFree(d_min_dist);
        cudaFree(d_min_vertex);
        if (d_parent) cudaFree(d_parent);
        return GP_ERR_CUDA;
    }
    
    // Initialize parent array if requested
    if (d_parent) {
        const vertex_t sentinel = 0xFFFFFFFF;
        for (int i = 0; i < V; ++i) {
            if (!ok(cudaMemcpy(d_parent + i, &sentinel, sizeof(vertex_t), cudaMemcpyHostToDevice))) {
                cudaFree(d_distance);
                cudaFree(d_visited);
                cudaFree(d_min_dist);
                cudaFree(d_min_vertex);
                cudaFree(d_parent);
                return GP_ERR_CUDA;
            }
        }
        // Set source parent to itself
        if (!ok(cudaMemcpy(d_parent + source, &source, sizeof(vertex_t), cudaMemcpyHostToDevice))) {
            cudaFree(d_distance);
            cudaFree(d_visited);
            cudaFree(d_min_dist);
            cudaFree(d_min_vertex);
            cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
    }
    
    // Dijkstra's algorithm
    const int TPB = 256;
    int blocks = (V + TPB - 1) / TPB;
    if (blocks <= 0) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    
    for (int iteration = 0; iteration < V; ++iteration) {
        // Find unvisited vertex with minimum distance
        if (!ok(cudaMemcpy(d_min_dist, &infinity, sizeof(weight_t), cudaMemcpyHostToDevice)) ||
            !ok(cudaMemset(d_min_vertex, 0, sizeof(vertex_t)))) {
            cudaFree(d_distance);
            cudaFree(d_visited);
            cudaFree(d_min_dist);
            cudaFree(d_min_vertex);
            if (d_parent) cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
        
        dijkstra_find_min_kernel<<<blocks, TPB>>>(d_distance, d_visited, V, d_min_dist, d_min_vertex);
        
        if (!ok(cudaGetLastError()) || !ok(cudaDeviceSynchronize())) {
            cudaFree(d_distance);
            cudaFree(d_visited);
            cudaFree(d_min_dist);
            cudaFree(d_min_vertex);
            if (d_parent) cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
        
        // Get the minimum vertex
        vertex_t u = 0;
        if (!ok(cudaMemcpy(&u, d_min_vertex, sizeof(vertex_t), cudaMemcpyDeviceToHost))) {
            cudaFree(d_distance);
            cudaFree(d_visited);
            cudaFree(d_min_dist);
            cudaFree(d_min_vertex);
            if (d_parent) cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
        
        // If all remaining vertices are unreachable, stop
        if (u >= V || d_distance[u] == infinity) break;
        
        // Mark vertex as visited
        int visited = 1;
        if (!ok(cudaMemcpy(d_visited + u, &visited, sizeof(int), cudaMemcpyHostToDevice))) {
            cudaFree(d_distance);
            cudaFree(d_visited);
            cudaFree(d_min_dist);
            cudaFree(d_min_vertex);
            if (d_parent) cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
        
        // Relax edges from vertex u
        edge_t degree = impl->row[u + 1] - impl->row[u];
        if (degree > 0) {
            int edge_blocks = (degree + TPB - 1) / TPB;
            if (edge_blocks <= 0) edge_blocks = 1;
            if (edge_blocks > 65535) edge_blocks = 65535;
            
            dijkstra_relax_kernel<<<edge_blocks, TPB>>>(impl->row, impl->col, impl->val,
                                                        u, d_distance, d_parent);
            
            if (!ok(cudaGetLastError()) || !ok(cudaDeviceSynchronize())) {
                cudaFree(d_distance);
                cudaFree(d_visited);
                cudaFree(d_min_dist);
                cudaFree(d_min_vertex);
                if (d_parent) cudaFree(d_parent);
                return GP_ERR_CUDA;
            }
        }
    }
    
    // Copy final distances to output
    if (!ok(cudaMemcpy(dist_out, d_distance, sizeof(weight_t) * V, cudaMemcpyDeviceToHost))) {
        cudaFree(d_distance);
        cudaFree(d_visited);
        cudaFree(d_min_dist);
        cudaFree(d_min_vertex);
        if (d_parent) cudaFree(d_parent);
        return GP_ERR_CUDA;
    }
    
    // Copy parent array if requested
    if (parent_or_null && d_parent) {
        if (!ok(cudaMemcpy(parent_or_null, d_parent, sizeof(vertex_t) * V, cudaMemcpyDeviceToHost))) {
            cudaFree(d_distance);
            cudaFree(d_visited);
            cudaFree(d_min_dist);
            cudaFree(d_min_vertex);
            cudaFree(d_parent);
            return GP_ERR_CUDA;
        }
    }
    
    // Cleanup
    cudaFree(d_distance);
    cudaFree(d_visited);
    cudaFree(d_min_dist);
    cudaFree(d_min_vertex);
    if (d_parent) cudaFree(d_parent);
    
    return GP_SUCCESS;
}