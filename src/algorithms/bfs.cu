#include "gpgraph/gpgraph.h"
#include <cuda_runtime.h>
#include <limits>


struct CudaCSRGraphImpl {
    vertex_t  V;
    edge_t    E;
    const edge_t*    row;   
    const vertex_t*  col;   
    const weight_t*  val;   
};
using Impl = CudaCSRGraphImpl;

__global__ void init_int_kernel(int* a, vertex_t n, int value) {
    vertex_t i = blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += gridDim.x * blockDim.x) a[i] = value;
}

__global__ void bfs_expand_kernel(const edge_t* __restrict__ row,
                                  const vertex_t* __restrict__ col,
                                  const vertex_t* __restrict__ frontier,
                                  int frontier_count,
                                  int level,
                                  int* __restrict__ depth,
                                  vertex_t* __restrict__ parent,
                                  vertex_t* __restrict__ next_frontier,
                                  int* __restrict__ next_count)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int idx = tid; idx < frontier_count; idx += stride) {
        vertex_t u = frontier[idx];
        edge_t begin = row[u];
        edge_t end   = row[u + 1];

        for (edge_t e = begin; e < end; ++e) {
            vertex_t v = col[e];
            if (atomicCAS(&depth[v], -1, level + 1) == -1) {
                if (parent) parent[v] = u;
                int pos = atomicAdd(next_count, 1);
                next_frontier[pos] = v;
            }
        }
    }
}

static inline bool ok(cudaError_t e) { return e == cudaSuccess; }

extern "C"
gpStatus gpBFS(const CudaCSRGraph* g,
               vertex_t source,
               int return_parent, vertex_t* parent_or_null,
               int return_depth,  int* depth_or_null)
{
    if (!g) return GP_ERR_BAD_INPUT;

    const Impl* impl = reinterpret_cast<const Impl*>(g);
    const vertex_t V = impl->V;

    if (V == 0) return GP_ERR_BAD_INPUT;
    if (source >= V) return GP_ERR_BAD_INPUT;

    int* d_depth = depth_or_null;
    bool depth_is_temporary = false;
    if (!return_depth) {
        if (!ok(cudaMalloc(&d_depth, sizeof(int) * V))) return GP_ERR_CUDA;
        depth_is_temporary = true;
    }

    vertex_t* d_parent = return_parent ? parent_or_null : nullptr;

    if (return_parent && d_parent == nullptr) {
        if (depth_is_temporary) cudaFree(d_depth);
        return GP_ERR_BAD_INPUT;
    }

    if (!ok(cudaMemset(d_depth, 0xFF, sizeof(int) * V))) {
        if (depth_is_temporary) cudaFree(d_depth);
        return GP_ERR_CUDA;
    }

    if (d_parent) {
        if (!ok(cudaMemset(d_parent, 0xFF, sizeof(vertex_t) * V))) {
            if (depth_is_temporary) cudaFree(d_depth);
            return GP_ERR_CUDA;
        }
    }

    if (!ok(cudaMemset(d_depth + source, 0, sizeof(int)))) {
        if (depth_is_temporary) cudaFree(d_depth);
        return GP_ERR_CUDA;
    }
    if (d_parent) {
        if (!ok(cudaMemcpy(d_parent + source, &source, sizeof(vertex_t), cudaMemcpyHostToDevice))) {
            if (depth_is_temporary) cudaFree(d_depth);
            return GP_ERR_CUDA;
        }
    }

    vertex_t* d_frontier_curr = nullptr;
    vertex_t* d_frontier_next = nullptr;
    int* d_next_count = nullptr;

    if (!ok(cudaMalloc(&d_frontier_curr, sizeof(vertex_t) * V)) ||
        !ok(cudaMalloc(&d_frontier_next, sizeof(vertex_t) * V)) ||
        !ok(cudaMalloc(&d_next_count, sizeof(int)))) {
        if (d_frontier_curr) cudaFree(d_frontier_curr);
        if (d_frontier_next) cudaFree(d_frontier_next);
        if (d_next_count)    cudaFree(d_next_count);
        if (depth_is_temporary) cudaFree(d_depth);
        return GP_ERR_CUDA;
    }

    if (!ok(cudaMemcpy(d_frontier_curr, &source, sizeof(vertex_t), cudaMemcpyHostToDevice))) {
        cudaFree(d_frontier_curr); cudaFree(d_frontier_next); cudaFree(d_next_count);
        if (depth_is_temporary) cudaFree(d_depth);
        return GP_ERR_CUDA;
    }

    int frontier_count = 1;
    int level = 0;

    while (frontier_count > 0) {
        if (!ok(cudaMemset(d_next_count, 0, sizeof(int)))) {
            cudaFree(d_frontier_curr); cudaFree(d_frontier_next); cudaFree(d_next_count);
            if (depth_is_temporary) cudaFree(d_depth);
            return GP_ERR_CUDA;
        }

        const int TPB = 256;
        int blocks = (frontier_count + TPB - 1) / TPB;
        if (blocks <= 0) blocks = 1;
        if (blocks > 65535) blocks = 65535;

        bfs_expand_kernel<<<blocks, TPB>>>(impl->row,
                                           impl->col,
                                           d_frontier_curr,
                                           frontier_count,
                                           level,
                                           d_depth,
                                           d_parent,
                                           d_frontier_next,
                                           d_next_count);

        if (!ok(cudaGetLastError()) || !ok(cudaDeviceSynchronize())) {
            cudaFree(d_frontier_curr); cudaFree(d_frontier_next); cudaFree(d_next_count);
            if (depth_is_temporary) cudaFree(d_depth);
            return GP_ERR_CUDA;
        }

        int next_count = 0;
        if (!ok(cudaMemcpy(&next_count, d_next_count, sizeof(int), cudaMemcpyDeviceToHost))) {
            cudaFree(d_frontier_curr); cudaFree(d_frontier_next); cudaFree(d_next_count);
            if (depth_is_temporary) cudaFree(d_depth);
            return GP_ERR_CUDA;
        }

        std::swap(d_frontier_curr, d_frontier_next);
        frontier_count = next_count;
        level++;
    }

    cudaFree(d_frontier_curr);
    cudaFree(d_frontier_next);
    cudaFree(d_next_count);

    if (depth_is_temporary) {
        cudaFree(d_depth);
    }

    return GP_SUCCESS;
}
