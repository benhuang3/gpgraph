#include "gpgraph/gpgraph.h"
#include <cuda_runtime.h>
#include <cassert>

// Internal opaque structure
struct CudaCSRGraphImpl {
    vertex_t  V;
    edge_t    E;
    const edge_t*    row;   // row offsets (device pointer, length V+1)
    const vertex_t*  col;   // column indices (device pointer, length E)
    const weight_t*  val;   // optional edge weights (device pointer, nullable)

    __host__ __device__
    inline edge_t row_start(vertex_t v) const { return row[v]; }

    __host__ __device__
    inline edge_t row_end(vertex_t v) const { return row[v+1]; }
};

// Convert opaque pointer type
using Impl = CudaCSRGraphImpl;

// Creation
gpStatus gpCreateGraphCSR(vertex_t V, edge_t E,
                          const edge_t* row_d,
                          const vertex_t* col_d,
                          const weight_t* val_d,
                          CudaCSRGraph** out) {
    if (!row_d || !col_d || !out) return GP_ERR_BAD_INPUT;
    auto* g = new Impl{V, E, row_d, col_d, val_d};
    *out = reinterpret_cast<CudaCSRGraph*>(g);
    return GP_SUCCESS;
}

// Destruction
void gpDestroyGraph(CudaCSRGraph* g) {
    if (!g) return;
    auto* impl = reinterpret_cast<Impl*>(g);
    delete impl; // does not free device memory; caller owns that
}

// Accessors (for algorithms)
__host__ __device__
inline edge_t gpGraphRowStart(const CudaCSRGraph* g, vertex_t v) {
    auto* impl = reinterpret_cast<const Impl*>(g);
    return impl->row[v];
}

__host__ __device__
inline edge_t gpGraphRowEnd(const CudaCSRGraph* g, vertex_t v) {
    auto* impl = reinterpret_cast<const Impl*>(g);
    return impl->row[v+1];
}
