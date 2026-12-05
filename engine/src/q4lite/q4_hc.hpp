// src/q4lite/q4_hc.hpp - see q4_hc.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// the fused read supports hc = 4, D = 2048, rank = 256, K = hc * D (Qwen4-35B-A3B) and 1..4 tokens
bool hc_fused_ok(int hc, int D, int rank, int K, int N);

// N tokens.  h [N][hc*D] -> x [N][D] (mixed input), raw [N][hc] (inject weights, when q_inj != null), through packed S8_K matrices (q int8 + ep fp32 scales).
// scratch: hn [N][hc*D], rot [N][hc*D], t [N][rank].  Same math as hc_norm + fwht128 + down GEMV + hc_down_act + fwht128 + up GEMV + hc_mix + inject GEMV.
void hc_read_fused(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up, const int8_t* q_inj, const float* e_inj, int hc, int D, int rank,
                   float eps, int N, float* hn, float* rot, float* t, float* raw, float* x, cudaStream_t s);

// prefill batches (HIP, N > 16, the 2-term WMMA GEMMs on): the same read in four launches (norm + FWHT + split, down + inject GEMM, act + FWHT + split, up GEMM + hc_mix), bit-identical to
// hc_norm + fwht128 + gemv_dense(down) + hc_down_act + fwht128 + gemv_dense(up) + hc_mix + gemv_dense(inject).  hn, rot, u ([cap_tokens][hc * D] floats) and t [N][rank] are scratch (hn is not
// produced).  false = not taken (nothing launched): use the separate kernels.
bool hc_read_prefill(const float* h, const float* norm_w, const uint8_t* w_down, int code_down, const uint8_t* w_up, int code_up, const uint8_t* w_inj, int code_inj, int hc, int D, int rank, float eps, int N,
                     float* hn, float* rot, float* u, size_t cap_tokens, float* t, float* raw, float* x, cudaStream_t s);

}  // namespace strata::q4lite::gpu
