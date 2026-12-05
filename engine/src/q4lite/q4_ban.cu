// src/q4lite/q4_ban.cu - see q4_ban.hpp.
#include "q4_ban.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

namespace strata::q4lite::gpu {

int* g_ban_ids = nullptr;
int g_ban_n = 0;

namespace {
std::vector<int> h_ban;

// grid (ceil(n/256), rows)
__global__ void ban_kernel(float* __restrict__ lg, int ld, int ncols, const int* __restrict__ ids, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = ids[i];
    if (t < ncols) lg[static_cast<size_t>(blockIdx.y) * ld + t] = -1e30f;
}
}  // namespace

bool ban_load(const std::string& path, int V, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = "cannot open " + path; return false; }
    std::vector<int> v;
    std::string line;
    long long bad = 0;
    while (std::getline(f, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream ss(line);
        long long x;
        while (ss >> x) {
            if (x >= 0 && x < V) v.push_back(static_cast<int>(x));
            else ++bad;
        }
        if (!ss.eof()) { err = path + ": not a list of integer token ids"; return false; }
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    if (v.empty()) { err = path + ": no token ids in [0, V)"; return false; }
    if (bad) std::fprintf(stderr, "ban tokens: %lld ids outside [0, %d) skipped\n", bad, V);
    ban_release();
    if (cudaMalloc(reinterpret_cast<void**>(&g_ban_ids), v.size() * sizeof(int)) != cudaSuccess ||
        cudaMemcpy(g_ban_ids, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "ban tokens: device upload failed";
        ban_release();
        return false;
    }
    g_ban_n = static_cast<int>(v.size());
    h_ban = std::move(v);
    return true;
}

void ban_release() {
    if (g_ban_ids) cudaFree(g_ban_ids);
    g_ban_ids = nullptr;
    g_ban_n = 0;
    h_ban.clear();
}

const int* ban_host_ids(int* n) {
    if (n) *n = static_cast<int>(h_ban.size());
    return h_ban.data();
}

void ban_apply_list(float* lg, int rows, int ld, int ncols, const int* ids, int n, cudaStream_t s) {
    if (n <= 0 || rows <= 0 || !ids) return;
    ban_kernel<<<dim3((n + 255) / 256, rows), 256, 0, s>>>(lg, ld, ncols, ids, n);
}

}  // namespace strata::q4lite::gpu
