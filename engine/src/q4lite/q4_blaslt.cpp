// src/q4lite/q4_blaslt.cpp - the hipBLASLt half of q4_blas.cu: handle, per-shape solution choice (timed once, remembered in a cache file) and the matmul.  Plain C++ against the
// HIP runtime, compiled WITHOUT the hip_compat shim (its CUDA-name macros collide with hipBLASLt's bf16 header); q4_blas.cu talks to it through q4_blaslt.hpp.
#include "q4_blaslt.hpp"

#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace strata::q4lite::lt {

namespace {

struct Key {
    int n, k, ldc, tb;
    bool operator<(const Key& o) const { return std::tie(n, k, ldc, tb) < std::tie(o.n, o.k, o.ldc, o.tb); }
};
struct Algo {
    bool ok = false;
    hipblasLtMatmulAlgo_t algo{};
};

struct State {
    std::mutex mu;
    hipblasLtHandle_t lt = nullptr;
    int version = 0;
    std::string arch;
    bool verbose = false;
    std::map<Key, Algo> algos;
    std::map<Key, int> file_idx;   // solution indices of the cache file
    std::string cache_path;
    hipEvent_t e0 = nullptr, e1 = nullptr;
};
State& st() {
    static State s;
    return s;
}

int t_bucket(int N) {
    int b = 32;
    while (b < N && b < (1 << 20)) b <<= 1;
    return b;
}

std::string exe_dir() {
#if defined(_WIN32)
    char p[4096] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, static_cast<DWORD>(sizeof(p)));
    std::string s(p, n);
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    std::string s(p, n > 0 ? static_cast<size_t>(n) : 0);
#endif
    const size_t k = s.find_last_of("\\/");
    return k == std::string::npos ? std::string() : s.substr(0, k + 1);
}

void load_cache(State& S) {
    const char* e = std::getenv("STRATA_Q4_HIPBLAS_CACHE");
    if (e && std::strcmp(e, "0") == 0) return;
    S.cache_path = (e && *e) ? std::string(e) : exe_dir() + "tuning/q4lite-" + S.arch + "-hipblaslt-" + std::to_string(S.version) + ".txt";
    std::ifstream in(S.cache_path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        Key k{};
        int idx = -1;
        if (std::sscanf(line.c_str(), "%d %d %d %d %d", &k.n, &k.k, &k.ldc, &k.tb, &idx) == 5 && idx >= 0) S.file_idx[k] = idx;
    }
    if (S.verbose) std::fprintf(stderr, "q4 hipblaslt: %s, hipBLASLt %d, cache %s (%zu entries)\n", S.arch.c_str(), S.version, S.cache_path.c_str(), S.file_idx.size());
}

void save_entry(State& S, const Key& k, int idx) {
    if (S.cache_path.empty()) return;
    const bool fresh = !std::ifstream(S.cache_path).good();
    std::ofstream out(S.cache_path, std::ios::app);
    if (!out) return;
    if (fresh) out << "# strata-q4-lite hipBLASLt solutions (" << S.arch << ", hipBLASLt " << S.version << "): rows K(effective) ldc N-bucket solution_index; f16 x f16 -> f32, A transposed\n";
    out << k.n << ' ' << k.k << ' ' << k.ldc << ' ' << k.tb << ' ' << idx << '\n';
}

struct Desc {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    ~Desc() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }
    bool init(int n, int k, int T, int ldc) {
        const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
        return hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatrixLayoutCreate(&a, HIP_R_16F, k, n, k) == HIPBLAS_STATUS_SUCCESS && hipblasLtMatrixLayoutCreate(&b, HIP_R_16F, k, T, k) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, T, ldc) == HIPBLAS_STATUS_SUCCESS;
    }
};

bool supported(State& S, Desc& d, hipblasLtMatmulAlgo_t& algo, size_t ws_bytes) {
    const float one = 1.0f, zero = 0.0f;
    size_t need = 0;
    return hipblaslt_ext::matmulIsAlgoSupported(S.lt, d.op, &one, d.a, d.b, &zero, d.c, d.c, algo, need) == HIPBLAS_STATUS_SUCCESS && need <= ws_bytes;
}

// the solution of a key: remembered, else the cache file's, else the fastest of the heuristic's candidates timed on this call's buffers (the real call is made afterwards)
Algo resolve(State& S, const Key& key, Desc& d, const void* A, const void* B, float* C, void* ws, size_t ws_bytes, hipStream_t hs) {
    auto it = S.algos.find(key);
    if (it != S.algos.end()) {
        if (!it->second.ok) return it->second;
        Algo a = it->second;
        if (supported(S, d, a.algo, ws_bytes)) return a;
        // the bucket's solution rejects this exact N: time the candidates for this call (not remembered)
    }
    Algo best;
    auto fi = S.file_idx.find(key);
    if (fi != S.file_idx.end() && it == S.algos.end()) {
        std::vector<int> ids{fi->second};
        std::vector<hipblasLtMatmulHeuristicResult_t> r;
        if (hipblaslt_ext::getAlgosFromIndex(S.lt, ids, r) == HIPBLAS_STATUS_SUCCESS && !r.empty() && r.front().state == HIPBLAS_STATUS_SUCCESS &&
            hipblaslt_ext::getIndexFromAlgo(r.front().algo) == fi->second && supported(S, d, r.front().algo, ws_bytes)) {
            best.ok = true;
            best.algo = r.front().algo;
            S.algos[key] = best;
            if (S.verbose) std::fprintf(stderr, "q4 hipblaslt: n=%d k=%d ldc=%d T<=%d solution %d (cache file)\n", key.n, key.k, key.ldc, key.tb, fi->second);
            return best;
        }
    }
    const float one = 1.0f, zero = 0.0f;
    hipblasLtMatmulPreference_t pref = nullptr;
    uint64_t wsb = ws_bytes;
    hipblasLtMatmulHeuristicResult_t res[16];
    int nres = 0;
    if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) return best;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb);
    const hipblasStatus_t hst = hipblasLtMatmulAlgoGetHeuristic(S.lt, d.op, d.a, d.b, d.c, d.c, pref, 16, res, &nres);
    hipblasLtMatmulPreferenceDestroy(pref);
    if (hst != HIPBLAS_STATUS_SUCCESS || nres <= 0) {
        if (S.verbose) std::fprintf(stderr, "q4 hipblaslt: no heuristic result for n=%d k=%d ldc=%d T<=%d\n", key.n, key.k, key.ldc, key.tb);
        if (it == S.algos.end()) S.algos[key] = best;
        return best;
    }
    float best_ms = 1e30f;
    for (int r = 0; r < nres; ++r) {
        if (res[r].state != HIPBLAS_STATUS_SUCCESS || res[r].workspaceSize > ws_bytes) continue;
        auto run = [&]() { return hipblasLtMatmul(S.lt, d.op, &one, A, d.a, B, d.b, &zero, C, d.c, C, d.c, &res[r].algo, ws, ws_bytes, hs); };
        if (run() != HIPBLAS_STATUS_SUCCESS) continue;
        hipEventRecord(S.e0, hs);
        const bool ok = run() == HIPBLAS_STATUS_SUCCESS && run() == HIPBLAS_STATUS_SUCCESS;
        hipEventRecord(S.e1, hs);
        if (hipEventSynchronize(S.e1) != hipSuccess || !ok) continue;
        float ms = 0.0f;
        hipEventElapsedTime(&ms, S.e0, S.e1);
        if (ms < best_ms) {
            best_ms = ms;
            best.ok = true;
            best.algo = res[r].algo;
        }
    }
    if (best.ok) {
        const int idx = hipblaslt_ext::getIndexFromAlgo(best.algo);
        if (S.verbose) std::fprintf(stderr, "q4 hipblaslt: n=%d k=%d ldc=%d T<=%d tuned over %d candidates: solution %d, %.3f ms\n", key.n, key.k, key.ldc, key.tb, nres, idx, best_ms / 2);
        if (it == S.algos.end()) save_entry(S, key, idx);
    }
    if (it == S.algos.end()) S.algos[key] = best;
    return best;
}

// hipBLASLt loads a solution's code object on its first launch (~0.2 s for the set here): run each solution of the cache file once on a small problem at load time instead of
// inside the first prompt
void warm(State& S) {
    std::vector<int> ids;
    for (const auto& kv : S.file_idx)
        if (std::find(ids.begin(), ids.end(), kv.second) == ids.end()) ids.push_back(kv.second);
    if (ids.empty() || std::getenv("STRATA_Q4_HIPBLAS_NOWARM")) return;
    constexpr int n = 256, k = 512, T = 64;
    void *A = nullptr, *B = nullptr, *C = nullptr;   // ~0.4 MB, no workspace (the solutions in use take none)
    if (hipMalloc(&A, size_t(n) * k * 2) != hipSuccess || hipMalloc(&B, size_t(T) * k * 2) != hipSuccess || hipMalloc(&C, size_t(n) * T * 4) != hipSuccess) {
        hipFree(A); hipFree(B); hipFree(C);
        return;
    }
    hipMemset(A, 0, size_t(n) * k * 2);
    hipMemset(B, 0, size_t(T) * k * 2);
    Desc d;
    int done = 0;
    if (d.init(n, k, T, n)) {
        std::vector<hipblasLtMatmulHeuristicResult_t> r;
        if (hipblaslt_ext::getAlgosFromIndex(S.lt, ids, r) == HIPBLAS_STATUS_SUCCESS) {
            const float one = 1.0f, zero = 0.0f;
            for (auto& h : r) {
                if (h.state != HIPBLAS_STATUS_SUCCESS || !supported(S, d, h.algo, 0)) continue;
                if (hipblasLtMatmul(S.lt, d.op, &one, A, d.a, B, d.b, &zero, C, d.c, C, d.c, &h.algo, nullptr, 0, nullptr) == HIPBLAS_STATUS_SUCCESS) ++done;
            }
        }
    }
    hipDeviceSynchronize();
    hipFree(A); hipFree(B); hipFree(C);
    if (S.verbose) std::fprintf(stderr, "q4 hipblaslt: warmed %d of %zu cached solutions\n", done, ids.size());
}

}  // namespace

bool init(int device, bool verbose) {
    State& S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    if (S.lt) return true;
    S.verbose = verbose;
    hipDeviceProp_t dp{};
    if (hipGetDeviceProperties(&dp, device) != hipSuccess) return false;
    S.arch = dp.gcnArchName;
    if (const size_t c = S.arch.find(':'); c != std::string::npos) S.arch.resize(c);
    size_t f0 = 0, f1 = 0, tot = 0;
    hipMemGetInfo(&f0, &tot);
    if (hipblasLtCreate(&S.lt) != HIPBLAS_STATUS_SUCCESS) {
        S.lt = nullptr;
        std::fprintf(stderr, "q4 hipblaslt: handle creation failed; the old prefill kernels stay\n");
        return false;
    }
    hipblasLtGetVersion(S.lt, &S.version);
    hipEventCreate(&S.e0);
    hipEventCreate(&S.e1);
    size_t fa = 0;
    hipMemGetInfo(&fa, &tot);
    load_cache(S);
    warm(S);
    hipMemGetInfo(&f1, &tot);
    if (S.verbose) std::fprintf(stderr, "q4 hipblaslt: device memory free %.1f MiB before the handle, %.1f after it, %.1f after the warm-up (of %.1f)\n", f0 / 1048576.0, fa / 1048576.0, f1 / 1048576.0, tot / 1048576.0);
    return true;
}

bool ready() { return st().lt != nullptr; }

bool gemm(int n, int k, int T, int ldc, const void* A, const void* B, float* C, void* ws, size_t ws_bytes, void* stream) {
    State& S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    if (!S.lt) return false;
    Desc d;
    if (!d.init(n, k, T, ldc)) return false;
    const hipStream_t hs = static_cast<hipStream_t>(stream);
    const Key key{n, k, ldc, t_bucket(T)};
    const Algo a = resolve(S, key, d, A, B, C, ws, ws_bytes, hs);
    if (!a.ok) return false;
    const float one = 1.0f, zero = 0.0f;
    const hipblasStatus_t r = hipblasLtMatmul(S.lt, d.op, &one, A, d.a, B, d.b, &zero, C, d.c, C, d.c, &a.algo, ws, ws_bytes, hs);
    if (r != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "q4 hipblaslt: matmul failed (status %d) for n=%d k=%d T=%d; that shape keeps the old kernels\n", static_cast<int>(r), n, k, T);
        S.algos[key] = Algo{};
        return false;
    }
    return true;
}

void release() {
    State& S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    S.algos.clear();
    if (S.e0) hipEventDestroy(S.e0);
    if (S.e1) hipEventDestroy(S.e1);
    S.e0 = S.e1 = nullptr;
    if (S.lt) hipblasLtDestroy(S.lt);
    S.lt = nullptr;
}

}  // namespace strata::q4lite::lt
