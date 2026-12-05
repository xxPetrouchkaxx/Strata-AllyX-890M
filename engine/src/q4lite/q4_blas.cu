// src/q4lite/q4_blas.cu - prefill dense projections through hipBLASLt (q4_blas.hpp): the S_K -> fp16 decode and activation kernels and the per-stream buffers; the hipBLASLt calls are
// in q4_blaslt.cpp.
#include "q4_blas.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

#if defined(STRATA_USE_HIP) && defined(Q4LITE_HIPBLASLT)
#include "ling32_dev.cuh"
#include "q4_blaslt.hpp"
#endif

namespace strata::q4lite::gpu {

int g_blas_min_n = 0;

#if defined(STRATA_USE_HIP) && defined(Q4LITE_HIPBLASLT)
namespace dk = strata::ling32::gpu::dev;

namespace {

constexpr size_t kMaxWeights = size_t(56) << 20;   // fp16 elements of the decoded copy (112 MB; a three-term 8192 x 2048 matrix fits): the trunk matrices fit, the output head [V, D] does not (it keeps the old path)

// The terms of a product (STRATA_Q4_HIPBLAS_SPLIT): term j multiplies weight piece wsel(j) by activation piece xsel(j) (0: fp16(v), 1: fp16(v - fp16(v))), laid side by side along a
// K of terms * K.  0: one term (fp16 x fp16); 1: + W_hi . x_lo; 2: + W_lo . x_hi; 3: both (three terms, near fp32).
struct Terms {
    int n, wsel, xsel;   // wsel / xsel: bit j = piece of term j
};
inline Terms terms_of(int mode) {
    switch (mode) {
    case 1: return {2, 0b00, 0b10};
    case 2: return {2, 0b10, 0b00};
    case 3: return {3, 0b010, 0b100};
    default: return {1, 0, 0};
    }
}

// one thread per 8 consecutive weights of a row: decode the S_K superblock bytes exactly as row_dot does (q * D * scale / 255), round the product to fp16 (and the remainder for a lo piece)
template <int C>
__global__ void __launch_bounds__(256) k_sk_to_f16(const uint8_t* __restrict__ W, int rows, int K, __half* __restrict__ out, int nterms, int wsel) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int k8 = K >> 3;
    if (i >= static_cast<size_t>(rows) * k8) return;
    const int row = static_cast<int>(i / k8), k = static_cast<int>(i - static_cast<size_t>(row) * k8) * 8;
    const int sb = k >> 8, in = k & 255, g = in >> 6;
    const uint8_t* blk = W + (static_cast<size_t>(row) * (K >> 8) + sb) * dk::Sk<C>::kBytes;
    const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
    const float eff = D * (static_cast<float>(blk[2 + g]) / 255.0f);
    uint32_t w[2];
    dk::load_w8<C>(blk + 6, in, w);
    union { __half h[8]; uint4 u; } hi, lo;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t byte = (w[j >> 2] >> (8 * (j & 3))) & 0xFFu;
        const float q = (C == 8) ? static_cast<float>(static_cast<int8_t>(byte)) : static_cast<float>(byte) - dk::Sk<C>::kHalf;
        const float v = q * eff;
        hi.h[j] = __float2half(v);
        lo.h[j] = __float2half(v - __half2float(hi.h[j]));
    }
    __half* o = out + static_cast<size_t>(row) * K * nterms + k;
    for (int t = 0; t < nterms; ++t) *reinterpret_cast<uint4*>(o + static_cast<size_t>(t) * K) = ((wsel >> t) & 1) ? lo.u : hi.u;
}

// x [N][K] float -> fp16 rows of nterms pieces (saturated to the fp16 range): piece hi = fp16(x), lo = fp16(x - hi)
__global__ void __launch_bounds__(256) k_x_to_f16(const float* __restrict__ x, int N, int K, __half* __restrict__ out, int nterms, int xsel) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int k4 = K >> 2;
    if (i >= static_cast<size_t>(N) * k4) return;
    const int t = static_cast<int>(i / k4), k = static_cast<int>(i - static_cast<size_t>(t) * k4) * 4;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + k);
    const float v[4] = {fminf(fmaxf(f.x, -65504.0f), 65504.0f), fminf(fmaxf(f.y, -65504.0f), 65504.0f), fminf(fmaxf(f.z, -65504.0f), 65504.0f), fminf(fmaxf(f.w, -65504.0f), 65504.0f)};
    union { __half h[4]; uint2 u; } hi, lo;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        hi.h[j] = __float2half(v[j]);
        lo.h[j] = __float2half(v[j] - __half2float(hi.h[j]));
    }
    __half* o = out + static_cast<size_t>(t) * K * nterms + k;
    for (int p = 0; p < nterms; ++p) *reinterpret_cast<uint2*>(o + static_cast<size_t>(p) * K) = ((xsel >> p) & 1) ? lo.u : hi.u;
}

struct StreamWs {
    __half* w16 = nullptr;
    size_t w_cap = 0;
    __half* x16 = nullptr;
    size_t x_cap = 0;
    void* lt_ws = nullptr;
    size_t lt_cap = 0;
};
struct State {
    std::mutex mu;
    int mode = 0;   // STRATA_Q4_HIPBLAS_SPLIT
    int device = 0;
    bool verbose = false, tried = false;   // tried: lt::init was called (once)
    std::map<cudaStream_t, StreamWs> ws;
    size_t lt_ws_bytes = 0;            // STRATA_Q4_HIPBLAS_WS_MB (default 0: solutions without a workspace)
    void* sc_w = nullptr;              // blas_set_scratch: engine buffers free between two hyper-connection reads
    size_t sc_w_bytes = 0;
    void* sc_x = nullptr;
    size_t sc_x_bytes = 0;
    bool armed = false;
};
State& st() {
    static State s;
    return s;
}

bool ensure(void** p, size_t& cap, size_t need_bytes) {
    if (need_bytes <= cap) return true;
    if (*p) cudaFree(*p);
    *p = nullptr;
    cap = 0;
    if (cudaMalloc(p, need_bytes) != cudaSuccess) { *p = nullptr; return false; }
    cap = need_bytes;
    return true;
}

}  // namespace

bool blas_available() { return true; }

bool blas_init(int device, bool verbose) {
    // the hipBLASLt handle is not created here: blas_early (q4_main, before the model load) makes it.  Created at engine init it leaves the MTP drafter's init (q4_main, after the
    // engine) failing with 'unspecified launch failure' on gfx1150 / Windows; created lazily the first prompt batch pays ~1.3 s.
    State& S = st();
    const char* sp = std::getenv("STRATA_Q4_HIPBLAS_SPLIT");
    S.mode = sp && sp[0] >= '0' && sp[0] <= '3' ? sp[0] - '0' : 0;
    if (!S.tried) {
        S.device = device;
        S.verbose = verbose;
    }
    const char* wm = std::getenv("STRATA_Q4_HIPBLAS_WS_MB");
    S.lt_ws_bytes = wm ? static_cast<size_t>(std::atoi(wm)) << 20 : 0;
    return true;
}

void blas_set_scratch(void* w, size_t w_bytes, void* x, size_t x_bytes) {
    State& S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    S.sc_w = w;
    S.sc_w_bytes = w ? w_bytes : 0;
    S.sc_x = x;
    S.sc_x_bytes = x ? x_bytes : 0;
    S.armed = false;
}

void blas_scratch_arm(bool on) { st().armed = on; }

void blas_early(int device) {
    State& S = st();
    const char* e = std::getenv("STRATA_Q4_HIPBLAS");
    if ((e && e[0] == '0') || S.tried) return;
    S.device = device;
    S.verbose = std::getenv("STRATA_Q4_HIPBLAS_VERBOSE") != nullptr;
    S.tried = true;
    lt::init(device, S.verbose);
}

void blas_prepare() {
    State& S = st();
    if (g_blas_min_n <= 0 || S.tried) return;
    S.tried = true;
    if (!lt::init(S.device, S.verbose)) g_blas_min_n = 0;
}

bool blas_dense(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    State& S = st();
    if (!W || !x || N < 1 || rows < 1 || (K & 255) || out_stride < rows) return false;
    if (!S.tried) {
        S.tried = true;
        if (!lt::init(S.device, S.verbose)) g_blas_min_n = 0;   // no handle: the old kernels for good
    }
    if (!lt::ready()) return false;
    if (code != 4 && code != 5 && code != 6 && code != 8) return false;
    const Terms tm = terms_of(S.mode);
    const int mul = tm.n;
    const size_t wn = static_cast<size_t>(rows) * K * mul;
    if (wn > kMaxWeights) return false;
    std::lock_guard<std::mutex> lk(S.mu);
    StreamWs& ws = S.ws[s];
    const size_t xn = static_cast<size_t>(N) * K * mul;
    // the fp16 copies go to the engine's idle buffers when they are armed and fit (no VRAM of our own: on a full iGPU a fresh 100 MB makes Windows evict and page back
    // ~1.5 s of other allocations once), else to buffers of our own
    auto overlap = [](const void* a, size_t ab, const void* b, size_t bb) { return a && b && static_cast<const char*>(a) < static_cast<const char*>(b) + bb && static_cast<const char*>(b) < static_cast<const char*>(a) + ab; };
    const size_t xb = static_cast<size_t>(N) * K * sizeof(float), ob = static_cast<size_t>(N) * out_stride * sizeof(float);
    auto usable = [&](void* p, size_t cap, size_t need) { return S.armed && p && need <= cap && !overlap(p, need, x, xb) && !overlap(p, need, out, ob); };
    __half* w16 = usable(S.sc_w, S.sc_w_bytes, wn * 2) ? static_cast<__half*>(S.sc_w) : nullptr;
    __half* x16 = usable(S.sc_x, S.sc_x_bytes, xn * 2) ? static_cast<__half*>(S.sc_x) : nullptr;
    if ((!w16 || !x16) && S.verbose) std::fprintf(stderr, "q4 hipblaslt: n=%d k=%d N=%d stages in buffers of its own (scratch %s)\n", rows, K, N, S.armed ? "too small / overlapping" : "not armed");
    if (!w16) {
        if (!ensure(reinterpret_cast<void**>(&ws.w16), ws.w_cap, wn * 2)) return false;
        w16 = ws.w16;
    }
    if (!x16) {
        if (!ensure(reinterpret_cast<void**>(&ws.x16), ws.x_cap, xn * 2)) return false;
        x16 = ws.x16;
    }
    if (S.lt_ws_bytes && !ensure(&ws.lt_ws, ws.lt_cap, S.lt_ws_bytes)) return false;
    const unsigned wb = static_cast<unsigned>((static_cast<size_t>(rows) * (K >> 3) + 255) / 256);
    switch (code) {
    case 4: k_sk_to_f16<4><<<wb, 256, 0, s>>>(W, rows, K, w16, tm.n, tm.wsel); break;
    case 5: k_sk_to_f16<5><<<wb, 256, 0, s>>>(W, rows, K, w16, tm.n, tm.wsel); break;
    case 6: k_sk_to_f16<6><<<wb, 256, 0, s>>>(W, rows, K, w16, tm.n, tm.wsel); break;
    default: k_sk_to_f16<8><<<wb, 256, 0, s>>>(W, rows, K, w16, tm.n, tm.wsel); break;
    }
    k_x_to_f16<<<static_cast<unsigned>((static_cast<size_t>(N) * (K >> 2) + 255) / 256), 256, 0, s>>>(x, N, K, x16, tm.n, tm.xsel);
    return lt::gemm(rows, K * mul, N, out_stride, w16, x16, out, S.lt_ws_bytes ? ws.lt_ws : nullptr, S.lt_ws_bytes, static_cast<void*>(s));
}

bool blas_dense_f32(const float* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    State& S = st();
    if (!W || !x || N < 1 || rows < 1 || K < 4 || (K & 3) || out_stride < rows) return false;
    if (!S.tried) {
        S.tried = true;
        if (!lt::init(S.device, S.verbose)) g_blas_min_n = 0;
    }
    if (!lt::ready()) return false;
    const Terms tm = terms_of(S.mode);
    const int mul = tm.n;
    const size_t wn = static_cast<size_t>(rows) * K * mul;
    if (wn > kMaxWeights) return false;
    std::lock_guard<std::mutex> lk(S.mu);
    StreamWs& ws = S.ws[s];
    const size_t xn = static_cast<size_t>(N) * K * mul;
    auto overlap = [](const void* a, size_t ab, const void* b, size_t bb) { return a && b && static_cast<const char*>(a) < static_cast<const char*>(b) + bb && static_cast<const char*>(b) < static_cast<const char*>(a) + ab; };
    const size_t xb = static_cast<size_t>(N) * K * sizeof(float), ob = static_cast<size_t>(N) * out_stride * sizeof(float);
    auto usable = [&](void* p, size_t cap, size_t need) { return S.armed && p && need <= cap && !overlap(p, need, x, xb) && !overlap(p, need, out, ob); };
    __half* w16 = usable(S.sc_w, S.sc_w_bytes, wn * 2) ? static_cast<__half*>(S.sc_w) : nullptr;
    __half* x16 = usable(S.sc_x, S.sc_x_bytes, xn * 2) ? static_cast<__half*>(S.sc_x) : nullptr;
    if (!w16) {
        if (!ensure(reinterpret_cast<void**>(&ws.w16), ws.w_cap, wn * 2)) return false;
        w16 = ws.w16;
    }
    if (!x16) {
        if (!ensure(reinterpret_cast<void**>(&ws.x16), ws.x_cap, xn * 2)) return false;
        x16 = ws.x16;
    }
    if (S.lt_ws_bytes && !ensure(&ws.lt_ws, ws.lt_cap, S.lt_ws_bytes)) return false;
    k_x_to_f16<<<static_cast<unsigned>((static_cast<size_t>(rows) * (K >> 2) + 255) / 256), 256, 0, s>>>(W, rows, K, w16, tm.n, tm.wsel);
    k_x_to_f16<<<static_cast<unsigned>((static_cast<size_t>(N) * (K >> 2) + 255) / 256), 256, 0, s>>>(x, N, K, x16, tm.n, tm.xsel);
    return lt::gemm(rows, K * mul, N, out_stride, w16, x16, out, S.lt_ws_bytes ? ws.lt_ws : nullptr, S.lt_ws_bytes, static_cast<void*>(s));
}

void blas_release() {
    // the per-stream buffers only: the hipBLASLt handle lives as long as the process (Q4Engine::init begins with destroy(), after blas_early has made it)
    State& S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    for (auto& kv : S.ws) {
        cudaFree(kv.second.w16);
        cudaFree(kv.second.x16);
        cudaFree(kv.second.lt_ws);
    }
    S.ws.clear();
}

#else
bool blas_available() { return false; }
bool blas_init(int, bool) { return false; }
bool blas_dense(const uint8_t*, int, int, int, const float*, int, float*, int, cudaStream_t) { return false; }
bool blas_dense_f32(const float*, int, int, const float*, int, float*, int, cudaStream_t) { return false; }
void blas_prepare() {}
void blas_early(int) {}
void blas_set_scratch(void*, size_t, void*, size_t) {}
void blas_scratch_arm(bool) {}
void blas_release() {}
#endif

}  // namespace strata::q4lite::gpu
