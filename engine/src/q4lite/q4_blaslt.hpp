// src/q4lite/q4_blaslt.hpp - the hipBLASLt calls of q4_blas.cu (q4_blaslt.cpp, compiled without the hip_compat shim).  C[t * ldc + r] = A_row(r) . B_row(t): A fp16 [n][k], B fp16 [T][k],
// C fp32, fp32 accumulation.  The solution of each (n, k, ldc, T bucket) is chosen once (q4_blas.hpp).
#pragma once

#include <cstddef>

namespace strata::q4lite::lt {

bool init(int device, bool verbose);
bool ready();
bool gemm(int n, int k, int T, int ldc, const void* A, const void* B, float* C, void* ws, size_t ws_bytes, void* stream);
void release();

}  // namespace strata::q4lite::lt
