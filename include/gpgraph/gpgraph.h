#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Status codes ----
typedef enum gpStatus{
    GP_SUCCESS = 0,
    GP_ERR_CUDA,
    GP_ERR_BAD_INPUT,
    GP_ERR_OOM
};

// ---- Opaque graph handle ----
typedef struct CudaCSRGraph CudaCSRGraph;

// ---- Type aliases ----
// Default: 32-bit vertices, 64-bit edges, float weights
typedef uint32_t vertex_t;
typedef uint64_t edge_t;
typedef float    weight_t;

// ---- Lifecycle ----
gpStatus gpInit(void);
gpStatus gpFinalize(void);

gpStatus gpCreateGraphCSR(vertex_t V, edge_t E,
                          const edge_t* row_offsets_d,
                          const vertex_t* col_indices_d,
                          const weight_t* edge_values_d,
                          CudaCSRGraph** out_graph);

void gpDestroyGraph(CudaCSRGraph* g);

// ---- Algorithms ----
gpStatus gpBFS(const CudaCSRGraph* g,
               vertex_t source,
               int return_parent, vertex_t* parent_or_null,
               int return_depth,  int* depth_or_null);

gpStatus gpSSSPDelta(const CudaCSRGraph* g,
                     vertex_t source,
                     weight_t delta,
                     weight_t* dist_out,
                     vertex_t* parent_or_null);

gpStatus gpSSSPDijkstra(const CudaCSRGraph* g,
                        vertex_t source,
                        weight_t* dist_out,
                        vertex_t* parent_or_null);

gpStatus gpPageRank(const CudaCSRGraph* g,
                    float damping,
                    float eps,
                    int max_iters,
                    float* rank_out);

gpStatus gpConnectedComponents(const CudaCSRGraph* g,
                               vertex_t* labels_out);

// ---- Error handling ----
const char* gpGetLastError(void);

#ifdef __cplusplus
}
#endif
