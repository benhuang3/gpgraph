#include "gpgraph/gpgraph.h"
#include <cuda_runtime_api.h>   
#include <string>

namespace {
thread_local std::string g_last_error;

inline void set_err(const char* s) noexcept {
    g_last_error = s ? s : "unknown error";
}

inline gpStatus from_cuda(cudaError_t e) noexcept {
    if (e == cudaSuccess) return GP_SUCCESS;
    set_err(cudaGetErrorString(e));
    return GP_ERR_CUDA;
}
} // anonymous namespace

extern "C" {

gpStatus gpInit(void) {
    return from_cuda(cudaSetDevice(0));
}

gpStatus gpFinalize(void) {
    return GP_SUCCESS;
}

const char* gpGetLastError(void) {
    return g_last_error.empty() ? "no error" : g_last_error.c_str();
}

} // extern "C"
