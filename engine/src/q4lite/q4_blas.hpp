// src/q4lite/q4_blas.hpp - the dense trunk projections of prefill batches through hipBLASLt (HIP builds linked with hipBLASLt; elsewhere every call returns false).
//
// blas_dense(W, code, rows, K, x, N, out, out_stride, s): out[t * out_stride + r] = W_row(r) . x[t] for an S_K matrix (codes 4, 5, 6, 8; K % 256 == 0) and float activations x [N][K].
// The S_K superblocks are decoded per call into an fp16 copy of the matrix (q * group scale rounded to fp16; nothing is kept between calls), the activations are rounded to fp16 (STRATA_Q4_HIPBLAS_SPLIT=1 / 2 / 3
// add the activation's / the weight's / both fp16 remainders as extra terms along a longer K: 2x / 2x / 3x the GEMM work), and hipBLASLt multiplies them with fp32 accumulation and fp32 output.  The hipBLASLt solution of each
// (rows, K, out_stride, N bucket) is picked once by timing the heuristic's candidates on the first call and remembered in <exe dir>/tuning/q4lite-<arch>-hipblaslt-<version>.txt
// (STRATA_Q4_HIPBLAS_CACHE=<file> elsewhere, =0 not at all).  Not a bit-identical path: the fp16 roundings move the logits at the 1e-3 level.
//
// Switches (read once by Q4Engine::init on HIP): STRATA_Q4_HIPBLAS=0 keeps the old kernels (Ling's WMMA GEMM / the GEMV); STRATA_Q4_HIPBLAS_MIN_N (default 96) is the smallest batch that
// takes this path, so decode (N = 1) and the speculative verify windows (N <= 16, inside HIP graphs) never reach it.  Returns false whenever it cannot run the call (the caller then
// uses the old kernels): an unsupported code, a matrix above the size cap (the output head), a failed allocation or a hipBLASLt error.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

extern int g_blas_min_n;   // 0 = off (CUDA, or STRATA_Q4_HIPBLAS=0); batches with at least this many tokens use blas_dense

bool blas_available();                    // linked with hipBLASLt
bool blas_init(int device, bool verbose);    // creates the hipBLASLt handle (false: the path stays off)
bool blas_dense(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
bool blas_dense_f32(const float* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
// fp16 staging in engine buffers that are idle between two hyper-connection reads (Q4Engine: u and rot, [max_tokens][hc * D] floats each); blas_scratch_arm(false) at the start of a
// hyper-connection read, (true) at its end.  Unarmed, too small or overlapping the call's input / output: buffers of our own.
void blas_set_scratch(void* w, size_t w_bytes, void* x, size_t x_bytes);
void blas_scratch_arm(bool on);
void blas_early(int device);              // q4_main, before the model is loaded: the hipBLASLt handle and its kernels first, so every later allocation is placed around them (STRATA_Q4_HIPBLAS=0: nothing)
void blas_prepare();                     // after the MTP drafter's init: creates the hipBLASLt handle if blas_early did not (else the first prompt batch does)
void blas_release();                      // frees the per-stream buffers (the handle stays for the process)

}  // namespace strata::q4lite::gpu
