// src/q4lite/q4_prof.hpp - opt-in section timer hook (STRATA_Q4_PROFILE=1 / --profile).  Q4Engine::forward installs a hook for the duration of a profiled call; the mixers
// (and anything else on the forward path) call prof_sec("name") at the END of a section: the hook syncs the stream and books the wall time since the previous mark to "name".
// No hook installed (the default): prof_sec is one load and a branch.
#pragma once

namespace strata::q4lite {

struct ProfHook {
    void (*fn)(void* ctx, const char* name) = nullptr;
    void* ctx = nullptr;
};
inline ProfHook& prof_hook() {
    static ProfHook h;
    return h;
}
inline void prof_sec(const char* name) {
    ProfHook& h = prof_hook();
    if (h.fn) h.fn(h.ctx, name);
}

}  // namespace strata::q4lite
