// src/q4lite/q4_gdn.cu - see q4_gdn.hpp.  The recurrence kernels are Flash-Next's (fused_gdn.cu, verify_kernels.cu, prefill/gdn_chunk.cu) compiled at the
// q4_lite geometry with STRATA_GDN_PAIR_GROUPED; this file adds the small glue kernels whose contract differs from the GGUF engine's (gates from raw projections,
// a prefill-form conv + silu + l2 kernel, the gated norm of the chunk path).  Plain CUDA: no tensor cores, no PTX, warp size 32 only in the reductions.
#include "q4_gdn.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/gdn_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::q4lite {
namespace {

constexpr int S = 128;       // head dim == the kernels' compile-time state size
constexpr int kWarp = 32;    // reduction width (the kernels below only need a power of two <= 32)
constexpr float kEps = 1e-6f;

// ssm_a = -exp(A_log)
__global__ void ssm_a_kernel(const float* __restrict__ A_log, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = -expf(A_log[i]);
}

// gate = ssm_a * softplus(a + dt_bias)  (ssm_a = -exp(A_log)),  beta = sigmoid(b);  F.softplus: x > 20 ? x : log1p(exp(x))
__global__ void gates_kernel(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ dt,
                             const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta, int hv, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int h = i % hv;
    const float v = a[i] + dt[h];
    const float sp = v > 20.0f ? v : log1pf(expf(v));
    gate[i] = sp * ssm_a[h];
    beta[i] = 1.0f / (1.0f + expf(-b[i]));
}

// Prefill-form conv: for token t and channel c, out = silu(sum_k w[c][k] * x[t - 3 + k]) with x = [hist(3) | qkv_0 .. qkv_{N-1}] (tap 0 = oldest);
// the first qk_heads 128-channel blocks (q then k) are then l2-normalised (x / sqrt(sum + eps), eps 1e-6).  Grid (N, conv_dim / 128), block 128.
// History is read, NOT written (conv_hist_kernel does that after every block has read it).
__global__ void __launch_bounds__(S) conv_l2_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                                    float* __restrict__ h, int C, int qk_heads, float eps) {
    __shared__ float part[S / kWarp];
    const int t = blockIdx.x;
    const int c = blockIdx.y * S + threadIdx.x;
    float x[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = t - 3 + k;   // index into the new inputs; negative: the history (j + 3 is its slot)
        x[k] = j >= 0 ? qkv[(size_t) j * C + c] : hist[(size_t) c * 3 + (j + 3)];
    }
    const float sum = x[0] * w[(size_t) c * 4] + x[1] * w[(size_t) c * 4 + 1] + x[2] * w[(size_t) c * 4 + 2] + x[3] * w[(size_t) c * 4 + 3];
    float y = sum / (1.0f + expf(-sum));
    if ((int) blockIdx.y < qk_heads) {
        float sq = y * y;
        for (int o = kWarp / 2; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & (kWarp - 1)) == 0) part[threadIdx.x / kWarp] = sq;
        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < S / kWarp; ++i) ss += part[i];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

// hist <- the last 3 entries of [hist | qkv_0 .. qkv_{N-1}] (each thread owns one channel, in place)
__global__ void conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int N, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float nh[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = N + j;   // index in [hist(3) | inputs]
        nh[j] = i < 3 ? hist[(size_t) c * 3 + i] : qkv[(size_t) (i - 3) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[(size_t) c * 3 + j] = nh[j];
}

// y[r] = oc[r] * rsqrt(mean(oc[r]^2) + eps) * gamma * sigmoid(z[r]) for rows of S (one block of S threads per row)
__global__ void __launch_bounds__(S) out_norm_kernel(const float* __restrict__ oc, const float* __restrict__ z, const float* __restrict__ gamma,
                                                     float* __restrict__ y, float eps) {
    __shared__ float part[S / kWarp];
    const size_t row = blockIdx.x;
    const float o = oc[row * S + threadIdx.x];
    float sq = o * o;
    for (int k = kWarp / 2; k > 0; k >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, k);
    if ((threadIdx.x & (kWarp - 1)) == 0) part[threadIdx.x / kWarp] = sq;
    __syncthreads();
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < S / kWarp; ++i) ss += part[i];
    const float zz = z[row * S + threadIdx.x];
    y[row * S + threadIdx.x] = o * rsqrtf(ss / (float) S + eps) * gamma[threadIdx.x] * (1.0f / (1.0f + expf(-zz)));
}

bool fail(std::string& err, const char* what) {
    err = what;
    return false;
}
bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
bool shape_ok(const GdnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.S != g.ssm_state_size || s.hk != g.ssm_k_heads || s.hv != g.ssm_v_heads || s.conv_k != 4 || s.S != S) {
        err = "gdn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}
inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }

void gates(const GdnShape& s, const GdnWeights& w, const float* a, const float* b, float* gate, float* beta, int N, cudaStream_t st) {
    const int total = N * s.hv;
    gates_kernel<<<(total + 127) / 128, 128, 0, st>>>(a, b, w.dt_bias, w.ssm_a, gate, beta, s.hv, total);
}

__global__ void set_keep_kernel(int32_t* keep, int n) { keep[0] = n; }
void set_keep(GdnScratch& sc, int n, cudaStream_t st) { set_keep_kernel<<<1, 1, 0, st>>>(sc.keep, n); }   // no host copy: nothing synchronises the stream

#if defined(STRATA_USE_HIP)
// ---- gfx11 wave32 WMMA chunked GDN recurrence (ported from prefill/kernels.cu, adapted for STRATA_GDN_PAIR_GROUPED + float y output)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define Q4_GDN_WMMA 1
#endif

constexpr int GW_HK  = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);
constexpr int GW_HV  = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);
constexpr int GW_C   = (2 * GW_HK + GW_HV) * S;
constexpr int GW_CK  = 16;
constexpr int GW_NW  = S / 16;
constexpr int GW_VPK = GW_HV / GW_HK;
constexpr int GW_KP  = S + 8;
constexpr int GW_AHEAD = 3;

typedef _Float16 gw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gw_h8  __attribute__((ext_vector_type(8)));
typedef _Float16 gw_h2  __attribute__((ext_vector_type(2)));
typedef float    gw_f8  __attribute__((ext_vector_type(8)));
typedef float    gw_f4  __attribute__((ext_vector_type(4)));

__device__ __forceinline__ gw_f8 gw_mma(gw_h16 a, gw_h16 b, gw_f8 c) {
#if defined(Q4_GDN_WMMA)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a; (void)b; (void)c;
    __builtin_trap();
#endif
}
struct GwSel { unsigned even, odd; };
__device__ __forceinline__ GwSel gw_sel(int hi) { return hi ? GwSel{0x01000504u, 0x03020706u} : GwSel{0x05040100u, 0x07060302u}; }
__device__ __forceinline__ gw_h16 gw_acc_to_b(gw_f8 x, GwSel ps) {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const gw_h2 p = {(_Float16)x[2 * m], (_Float16)x[2 * m + 1]};
        const unsigned own = __builtin_bit_cast(unsigned, p);
#if defined(Q4_GDN_WMMA)
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m]     = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(gw_h16, wd);
}
__device__ __forceinline__ gw_h16 gw_ld(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(gw_h16, ab);
}
__device__ __forceinline__ void gw_lds_wait() {
#if defined(Q4_GDN_WMMA)
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}
__device__ __forceinline__ void gw_lds_barrier() {
#if defined(Q4_GDN_WMMA)
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__global__ void __launch_bounds__(32 * GW_VPK) q4_gdn_wmma_prep_kernel(
    const float* __restrict__ h, const float* __restrict__ gate,
    const float* __restrict__ beta, _Float16* __restrict__ tp, int64_t T) {
    __shared__ float sa[GW_VPK][GW_CK * GW_CK], sg[GW_VPK][GW_CK], sb[GW_VPK][GW_CK];
    const int qh = blockIdx.x, ch = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
#if defined(STRATA_GDN_PAIR_GROUPED)
    const int vh = qh * GW_VPK + w;
#else
    const int vh = qh + w * GW_HK;
#endif
    const int64_t t0 = (int64_t)ch * GW_CK;
    gw_f8 kk = {}, qk = {};
    {
        const bool ok = t0 + c < T;
        const float* ht = h + (ok ? t0 + c : 0) * GW_C;
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            gw_h16 ka, qa;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const gw_f4 k4 = *reinterpret_cast<const gw_f4*>(ht + GW_HK * S + qh * S + 16 * j + 4 * i);
                const gw_f4 q4 = *reinterpret_cast<const gw_f4*>(ht + qh * S + 16 * j + 4 * i);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    ka[4 * i + e] = (_Float16)(ok ? k4[e] : 0.0f);
                    qa[4 * i + e] = (_Float16)(ok ? q4[e] : 0.0f);
                }
            }
            kk = gw_mma(ka, ka, kk);
            qk = gw_mma(qa, ka, qk);
        }
    }
    if (l < GW_CK) {
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * GW_HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < GW_CK; o <<= 1) {
            const float u = __shfl_up(g, o, GW_CK);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * GW_HV + vh] : 0.0f;
    }
    gw_lds_wait();
    _Float16* out = tp + ((int64_t)ch * GW_HV + vh) * (2 * GW_CK * GW_CK);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 2 * v + hi;
        sa[w][t * GW_CK + c] = c < t ? sb[w][t] * __expf(sg[w][t] - sg[w][c]) * kk[v] : 0.0f;
        out[GW_CK * GW_CK + t * GW_CK + c] = (_Float16)(c <= t ? __expf(sg[w][t] - sg[w][c]) * qk[v] : 0.0f);
    }
    gw_lds_wait();
    if (l < GW_CK) {
        float tc[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * GW_CK + k], tc[k], v);
            tc[t] = v;
            out[t * GW_CK + c] = (_Float16)v;
        }
    }
}

struct GwChunk {
    gw_f4 k0, k1, q0, q1, v0, v1;
    float g, b;
    unsigned tp;
};
__device__ __forceinline__ void gw_load(GwChunk& in, const float* __restrict__ h, const float* __restrict__ gate,
                                        const float* __restrict__ beta, const unsigned* __restrict__ tp, int64_t t0,
                                        int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const float* ht = h + std::min<int64_t>(t0 + t, T - 1) * GW_C;
    in.tp = tp[((t0 / GW_CK) * GW_HV + vh) * (GW_CK * GW_CK) + threadIdx.x];
    in.k0 = *reinterpret_cast<const gw_f4*>(ht + GW_HK * S + qh * S + r);
    in.k1 = *reinterpret_cast<const gw_f4*>(ht + GW_HK * S + qh * S + r + 4);
    in.q0 = *reinterpret_cast<const gw_f4*>(ht + qh * S + r);
    in.q1 = *reinterpret_cast<const gw_f4*>(ht + qh * S + r + 4);
    in.v0 = *reinterpret_cast<const gw_f4*>(ht + 2 * GW_HK * S + vh * S + r);
    in.v1 = *reinterpret_cast<const gw_f4*>(ht + 2 * GW_HK * S + vh * S + r + 4);
    if (threadIdx.x < GW_CK) {
        const int64_t tl = std::min<int64_t>(t0 + threadIdx.x, T - 1);
        in.g = gate[tl * GW_HV + vh];
        in.b = beta[tl * GW_HV + vh];
    }
}
__device__ __forceinline__ unsigned gw_touch(const float* __restrict__ h, const float* __restrict__ z, int64_t t0,
                                             int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= T) return 0u;
    const float* p = kind == 0 ? h + (t0 + t) * GW_C + GW_HK * S + qh * S
                   : kind == 1 ? h + (t0 + t) * GW_C + qh * S
                   : kind == 2 ? h + (t0 + t) * GW_C + 2 * GW_HK * S + vh * S
                               : z + (t0 + t) * GW_HV * S + vh * S;
    return __float_as_uint(p[32 * (part & 3)]);
}

__global__ void __launch_bounds__(GW_NW * 32) q4_gdn_wmma_scan_kernel(
    float* __restrict__ state, const float* __restrict__ h,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ gamma,
    const unsigned* __restrict__ tp, float eps,
    float* __restrict__ y_out, int64_t T) {
    __shared__ __attribute__((aligned(16))) _Float16 sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[S * GW_CK], stp[2 * GW_CK * GW_CK];
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * S], so[GW_CK * S], sn[GW_CK * GW_NW];
    __shared__ float sg[GW_CK], sb[GW_CK], sgam[S];
    const _Float16 *st_ = stp, *sp_ = stp + GW_CK * GW_CK;
    const int vh = blockIdx.x;
#if defined(STRATA_GDN_PAIR_GROUPED)
    const int qh = vh / GW_VPK;
#else
    const int qh = vh % GW_HK;
#endif
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;
    const size_t rs = (size_t)GW_HV * S;
    const GwSel ps = gw_sel(hi);
    gw_f8 s[S / 16];
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = state[(size_t)(16 * j + 2 * v + hi) * rs + (size_t)vh * S + col];
    if (threadIdx.x < S) sgam[threadIdx.x] = gamma[threadIdx.x];
    const float out_scale = rsqrtf((float)S);
    GwChunk cur;
    gw_load(cur, h, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    gw_f4 z0 = {}, z1 = {};
    auto store_rows = [&](int64_t c0) {
        if (c0 + st >= T) return;
        const float* o = &so[st * S + sr];
        gw_f4 r0, r1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r0[i] = o[i] / (1.0f + __expf(-z0[i]));
            r1[i] = o[i + 4] / (1.0f + __expf(-z1[i]));
        }
        float* dst = y_out + (c0 + st) * (GW_HV * S) + vh * S + sr;
        *reinterpret_cast<gw_f4*>(dst) = r0;
        *reinterpret_cast<gw_f4*>(dst + 4) = r1;
    };
    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        {
            gw_h8 kh, qq;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh[i] = (_Float16)(i < 4 ? cur.k0[i] : cur.k1[i - 4]);
                qq[i] = (_Float16)(i < 4 ? cur.q0[i] : cur.q1[i - 4]);
                skt[(sr + i) * GW_CK + st] = kh[i];
            }
            *reinterpret_cast<uint4*>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh);
            *reinterpret_cast<uint4*>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq);
            *reinterpret_cast<gw_f4*>(&sv[st * S + sr]) = cur.v0;
            *reinterpret_cast<gw_f4*>(&sv[st * S + sr + 4]) = cur.v1;
            reinterpret_cast<unsigned*>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < GW_CK) {
                const bool ok = t0 + l < T;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < GW_CK; o <<= 1) {
                    const float u = __shfl_up(g, o, GW_CK);
                    if (l >= o) g += u;
                }
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + GW_CK < T) gw_load(cur, h, gate, beta, tp, t0 + GW_CK, T, vh, qh);
        const unsigned touch_now = gw_touch(h, z, t0 + GW_AHEAD * GW_CK, T, vh, qh);
        gw_lds_barrier();
        if (t0 > 0) store_rows(t0 - GW_CK);
        __asm__ volatile("" ::"v"(touched));
        touched = touch_now;
        {
            const int64_t tz = std::min<int64_t>(t0 + st, T - 1);
            z0 = *reinterpret_cast<const gw_f4*>(z + tz * GW_HV * S + vh * S + sr);
            z1 = *reinterpret_cast<const gw_f4*>(z + tz * GW_HV * S + vh * S + sr + 4);
        }
        gw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            const gw_h16 b = gw_acc_to_b(s[j], ps);
            x  = gw_mma(gw_ld(sk + c * GW_KP + 16 * j), b, x);
            qs = gw_mma(gw_ld(sq + c * GW_KP + 16 * j), b, qs);
        }
        gw_f8 yv;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            yv[v] = sb[t] * (sv[t * S + col] - __expf(sg[t]) * x[v]);
        }
        const gw_f8 d = gw_mma(gw_ld(st_ + c * GW_CK), gw_acc_to_b(yv, ps), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[2 * v + hi]) * qs[v];
        o = gw_mma(gw_ld(sp_ + c * GW_CK), gw_acc_to_b(d, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += __shfl_xor(p, m);
            if (c == 0) sn[(2 * v + hi) * GW_NW + w] = p;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[2 * v + hi]) * d[v];
        const gw_h16 db = gw_acc_to_b(dd, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < S / 16; ++j) s[j] = gw_mma(gw_ld(skt + (16 * j + c) * GW_CK), db, s[j] * eg);
        gw_lds_barrier();
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            const gw_f4 n0 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW]), n1 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * S + col] = o[v] * rsqrtf(ss * (1.0f / S) + eps) * g_col;
        }
    }
    __asm__ volatile("" ::"v"(touched));
    gw_lds_barrier();
    store_rows((T - 1) / GW_CK * GW_CK);
    __asm__ volatile("" : "+s"(state));
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) state[(size_t)(16 * j + 2 * v + hi) * rs + (size_t)vh * S + col] = s[j][v];
}

bool q4_gdn_wmma_gfx11() {
    static const bool ok = [] {
        const char* e = std::getenv("STRATA_Q4_GDN_WMMA");
        if (e && e[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp dp{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&dp, dev) != cudaSuccess) return false;
        return std::strncmp(dp.gcnArchName, "gfx11", 5) == 0;
    }();
    return ok;
}
#endif

}  // namespace

size_t gdn_state_bytes(const GdnShape& s) { return (size_t) s.hv * s.S * s.S * sizeof(float); }
size_t gdn_hist_bytes(const GdnShape& s) { return (size_t) s.conv_dim() * (s.conv_k - 1) * sizeof(float); }

size_t gdn_scratch_bytes(const GdnShape& s, int max_n) {
    return al16((size_t) max_n * s.conv_dim() * 4) + 2 * al16((size_t) max_n * s.hv * 4) + al16((size_t) max_n * s.val_dim() * 4) + 16;
}
bool gdn_scratch_assign(const GdnShape& s, int max_n, void* base, GdnScratch& o) {
    if (!base) return false;
    uint8_t* p = (uint8_t*) base;
    o.max_n = max_n;
    o.h = (float*) p;    p += al16((size_t) max_n * s.conv_dim() * 4);
    o.gate = (float*) p; p += al16((size_t) max_n * s.hv * 4);
    o.beta = (float*) p; p += al16((size_t) max_n * s.hv * 4);
    o.oc = (float*) p;   p += al16((size_t) max_n * s.val_dim() * 4);
    o.keep = (int32_t*) p;
    return true;
}
size_t gdn_verify_bytes(const GdnShape& s) {
    const size_t n = kGdnVerifyMax;
    return 2 * al16(n * s.conv_dim() * 4) + 2 * al16(n * s.hv * 4) + al16(n * s.val_dim() * 4);
}
bool gdn_verify_assign(const GdnShape& s, void* base, GdnVerifyBuf& o) {
    if (!base) return false;
    const size_t n = kGdnVerifyMax;
    uint8_t* p = (uint8_t*) base;
    o.qkv = (float*) p;  p += al16(n * s.conv_dim() * 4);
    o.h = (float*) p;    p += al16(n * s.conv_dim() * 4);
    o.gate = (float*) p; p += al16(n * s.hv * 4);
    o.beta = (float*) p; p += al16(n * s.hv * 4);
    o.z = (float*) p;
    o.n = 0;
    return true;
}

void gdn_ssm_a_from_alog(const float* A_log, float* ssm_a, int hv, cudaStream_t st) { ssm_a_kernel<<<(hv + 127) / 128, 128, 0, st>>>(A_log, ssm_a, hv); }

void gdn_state_reset(const GdnShape& s, const GdnState& st, cudaStream_t stream) {
    cudaMemsetAsync(st.S, 0, gdn_state_bytes(s), stream);
    cudaMemsetAsync(st.hist, 0, gdn_hist_bytes(s), stream);
}

bool gdn_run(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv, const float* z, const float* a, const float* b,
             int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) return fail(err, "gdn_run: N out of range of the scratch");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    namespace K = strata::kernels;
    gates(s, w, a, b, sc.gate, sc.beta, N, stream);
    if (N == 1) {   // decode: the fused Flash-Next kernels
        K::fused_gdn_conv_l2(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps, stream);
        K::fused_gdn_step_norm(st.S, sc.h, sc.h + (size_t) s.hk * S, sc.h + (size_t) 2 * s.hk * S, sc.gate, sc.beta, z, w.norm, kEps, y, s.hk, s.hv, stream);
        return launch_ok(err, "gdn_run(decode)");
    }
    conv_l2_kernel<<<dim3(N, C / S), S, 0, stream>>>(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps);
    conv_hist_kernel<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, qkv, N, C);
    if (!launch_ok(err, "gdn_run(conv)")) return false;
    // the 64-token chunks (FP32 chunk-parallel scan, prefill/gdn_chunk.cu) then the remainder through the window kernels in groups of <= 16
#if defined(STRATA_USE_HIP)
    // gfx11 wave32 WMMA chunked recurrence (16-token chunks, fused out_norm, handles any N >= 64 without remainder loop; STRATA_Q4_GDN_WMMA=0 disables)
    if (N >= 64 && q4_gdn_wmma_gfx11()) {
        const int64_t nch = (N + GW_CK - 1) / GW_CK;
        _Float16* tp = reinterpret_cast<_Float16*>(sc.oc);
        q4_gdn_wmma_prep_kernel<<<dim3(GW_HK, (unsigned)nch), 32 * GW_VPK, 0, stream>>>(sc.h, sc.gate, sc.beta, tp, N);
        q4_gdn_wmma_scan_kernel<<<GW_HV, GW_NW * 32, 0, stream>>>(st.S, sc.h, sc.gate, sc.beta, z, w.norm,
                                                                   reinterpret_cast<const unsigned*>(tp), kEps, y, N);
        return launch_ok(err, "gdn_run(wmma)");
    }
    // HIP: the FP32 chunk scan of prefill/gdn_chunk.cu runs too (its wmma variant is CUDA-only); STRATA_Q4_HIP_NO_CHUNK=1 sends every token through the window kernels (A/B)
    static const bool no_chunk = std::getenv("STRATA_Q4_HIP_NO_CHUNK") != nullptr;
    const int T64 = no_chunk ? 0 : N / 64 * 64;
#else
    // Pascal (sm_60 / sm_61) cannot give prefill/gdn_chunk.cu its dynamic shared memory (> 48 KB per block: "gdn_chunk kkt: invalid argument"): below compute capability 7 every token goes through the
    // window kernels, as on HIP.  STRATA_Q4_NO_CHUNK=1 forces that path on any card (A/B)
    static const bool no_chunk = [] {
        if (std::getenv("STRATA_Q4_NO_CHUNK") != nullptr) return true;
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) return major < 7;
        return false;
    }();
    const int T64 = no_chunk ? 0 : N / 64 * 64;
#endif
    if (T64 > 0) {
        strata::prefill::gdn_chunk_recurrence(st.S, sc.h, sc.gate, sc.beta, sc.oc, T64, stream);
        out_norm_kernel<<<T64 * s.hv, S, 0, stream>>>(sc.oc, z, w.norm, y, kEps);
        if (!launch_ok(err, "gdn_run(chunk)")) return false;
    }
    for (int t0 = T64; t0 < N; t0 += kGdnVerifyMax) {
        const int n = std::min(kGdnVerifyMax, N - t0);
        set_keep(sc, n, stream);
        K::gdn_step_norm_multi(st.S, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                               kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, nullptr, stream);       // outputs, state untouched
        K::gdn_step_norm_multi(st.S, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                               kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, sc.keep, stream);       // commit: state advances n tokens
    }
    return launch_ok(err, "gdn_run(tail)");
}

bool gdn_verify(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, const float* qkv, const float* z, const float* a,
                const float* b, int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > kGdnVerifyMax) return fail(err, "gdn_verify: N out of range");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    namespace K = strata::kernels;
    gates(s, w, a, b, vb.gate, vb.beta, N, stream);
    cudaMemcpyAsync(vb.qkv, qkv, (size_t) N * C * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(vb.z, z, (size_t) N * s.val_dim() * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    K::gdn_conv_l2_multi(st.hist, qkv, w.conv, vb.h, C, qk_heads, kEps, N, stream);     // history NOT written
    K::gdn_step_norm_multi(st.S, vb.h, C, vb.gate, vb.beta, z, w.norm, kEps, y, s.hk, s.hv, N, nullptr, stream);   // state NOT written
    vb.n = N;
    (void) sc;
    return launch_ok(err, "gdn_verify");
}

// graph form of the commit: the window size n is a constant of the graph, the accepted count is read from DEVICE memory (0 .. n leaves nothing to do for 0)
bool gdn_commit_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb, int n, const int32_t* keep_dev, cudaStream_t stream,
                    std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kGdnVerifyMax) return fail(err, "gdn_commit_dev: n out of range");
    namespace K = strata::kernels;
    const int C = s.conv_dim();
    K::gdn_conv_commit(st.hist, vb.qkv, C, keep_dev, stream);
    K::gdn_step_norm_multi(st.S, vb.h, C, vb.gate, vb.beta, vb.z, w.norm, kEps, sc.oc, s.hk, s.hv, n, keep_dev, stream);
    return launch_ok(err, "gdn_commit_dev");
}

bool gdn_commit(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n_keep < 0 || n_keep > vb.n) return fail(err, "gdn_commit: n_keep out of range");
    if (n_keep == 0) { vb.n = 0; return true; }
    namespace K = strata::kernels;
    const int C = s.conv_dim();
    set_keep(sc, n_keep, stream);
    K::gdn_conv_commit(st.hist, vb.qkv, C, sc.keep, stream);
    K::gdn_step_norm_multi(st.S, vb.h, C, vb.gate, vb.beta, vb.z, w.norm, kEps, sc.oc, s.hk, s.hv, vb.n, sc.keep, stream);
    vb.n = 0;
    return launch_ok(err, "gdn_commit");
}

}  // namespace strata::q4lite
