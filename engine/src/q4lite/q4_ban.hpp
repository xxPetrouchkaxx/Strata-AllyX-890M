// src/q4lite/q4_ban.hpp - STRATA_Q4_BAN_TOKENS / --ban-tokens: token ids whose logits are forced to -1e30 right after the lm_head (opt-in; unset = no kernel, no buffer).
// The list is a text file of integer token ids (whitespace / newline separated, '#' comments).  It is uploaded once at startup as an int32 index list; the mask kernel is
// launch-only (capturable): it runs inside the decode graphs, the verify windows (greedy and sampling) and the MTP drafter's head.
#pragma once

#include <cuda_runtime.h>
#include <string>

namespace strata::q4lite::gpu {

// device index list of the banned ids (sorted, unique, all < V); nullptr / 0 when the feature is off
extern int* g_ban_ids;
extern int g_ban_n;

// reads the file, keeps the ids in [0, V), uploads them.  false + err on a read error or an empty list.
bool ban_load(const std::string& path, int V, std::string& err);
void ban_release();
// the sorted host copy of the list (for the MTP screen head's index remap)
const int* ban_host_ids(int* n);

// lg[r * ld + ids[i]] = -1e30f for r < rows, i < n with ids[i] < ncols.  No launch when n == 0.
void ban_apply_list(float* lg, int rows, int ld, int ncols, const int* ids, int n, cudaStream_t s);
// the global list; no-op when the feature is off
inline void ban_apply(float* lg, int rows, int ld, int ncols, cudaStream_t s) {
    if (g_ban_n > 0 && rows > 0) ban_apply_list(lg, rows, ld, ncols, g_ban_ids, g_ban_n, s);
}

}  // namespace strata::q4lite::gpu
