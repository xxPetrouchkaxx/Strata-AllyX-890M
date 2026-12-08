# Strata for ROG Xbox Ally X (Radeon 890M / gfx1150) — Qwen4-35B-A3B Optimization

<p align="center">
  <b>English</b> | <a href="README.ja.md">日本語</a> | <a href="README_UPSTREAM.md">Upstream README</a>
</p>

![Qwen4-35B-A3B on ROG Xbox Ally X](docs/images/hero_allyx_qwen4.jpg)

Windows 11 / AMD HIP (`gfx1150`, RDNA 3.5) optimizations for running **Qwen4-35B-A3B** (35B MoE / 3B active + 20B Q8_0 PLE on SSD + 2B MTP) at high throughput and up to **256K–320K context (`--kv int8`)** on handheld 24GB unified-memory APUs such as the **ROG Xbox Ally X (AMD Ryzen AI Z2 Extreme / Radeon 890M)**.

Forked from [Niko1221/Strata](https://github.com/Niko1221/Strata) under the original **MIT License**.

- **2K Prefill + MTP**: **`426.2 tok/s`** (`4.69 s` — **5.9×** faster than `llama.cpp` Vulkan, **2.7×** faster than stock `strata-q4-lite`)
- **Code-Edit Decode**: **`50.1 tok/s`** (peak **`50.25 tok/s`**; 3 consecutive runs >50 tok/s: `50.25 / 50.14 / 50.03 tok/s`, 100% `IDENTICAL` greedy; up from `45.8 tok/s`) via lossless N-gram + MTP K=2 hybrid speculation with O(1) hash-indexed N-gram lookup, bucketed windows and fixed-cap N-gram tuning (`STRATA_Q4_NGRAM_ADAPT=0`, `STRATA_Q4_NGRAM_DRAFT=7`, `STRATA_Q4_NGRAM_CHAIN=0`) baked into `start_strata_qwen4.ps1`
- **Long Context**: **`256K` daily preset / up to `320K` verified** (`--kv int8`, all 10,240 experts resident in VRAM; **`342 tok/s`** prefill / **`25.0 tok/s`** decode at 32K-class (28K-token) prompts with **4/4 = 100%** Needle-in-a-Haystack retrieval, updated MTP head)
- **Zero-Regression Verification**: Identical greedy output (`64/64` tokens `IDENTICAL`) across 2K / LRU / code-edit benchmarks, and matching pass/fail across 6 domains vs stock 64K `fp16` (**1.96×** faster 8K prefill)
- **Optional Language-Safe GPU Logit Mask**: Zero-overhead (`~0.1%`) GPU token ban (`STRATA_Q4_BAN_TOKENS`) eliminating non-JIS simplified Chinese character leaks in Japanese outputs (`3 → 0` chars; disable with `-AllowChinese`)

---

## Benchmarks

### 1. Speed Optimization Progression (64K Context, Greedy `temp=0.0`)

![Speed Optimization Benchmark (EN)](docs/images/benchmark_speed_card_en.png)

### 2. 256K `int8` Long-Context & 6-Domain Inference Evaluation

![Long-Context & 6-Domain Eval (EN)](docs/images/benchmark_longctx_eval_card_en.png)

### 3. 30-Minute Sustained Thermal & Throughput Test

![30-Minute Sustained Thermal & Throughput Test](docs/images/benchmark_30min_thermal_card.png)

- **Load**: **30.7 min** of continuous generation (**49,051 tokens**, 7 phases alternating from-scratch and code-edit, 0 errors), AC + Turbo, `Server16G` preset (256K `int8`)
- **Temperature**: steady **`79.0°C`** after an initial peak of `86.9°C`
- **Throttling**: cold vs 25-min warm from-scratch decode **`24.9 → 24.3 tok/s` (`-2.4%`)** — virtually no thermal throttling
- **Final phase (25–30 min, 9.7K-token code edit)**: **`350.5 tok/s`** prefill / **`33.1 tok/s`** decode

---

## 10 Custom Optimizations Over Stock `strata-q4-lite`

All engine commits (#1–#8) are verified 100% lossless on greedy (`temp=0.0`) outputs (#9 only changes sampled requests, `temperature > 0`; #10 is server-side telemetry only; greedy output is untouched):

| # | Commit | Env / Flag | Optimization | Measured Impact |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `c77f1aa` | `STRATA_Q4_NGRAM=1` | Lossless N-gram / prompt-lookup drafter chained with MTP K=2 | Code-edit decode **`45.8 tok/s`** (peak `47.6 tok/s`) |
| 2 | `d07ea21` | Enabled by default / `STRATA_Q4_PROFILE=1` | Windows OS file-cached Q8_0 PLE SSD reads + per-op profiler | 2K PLE I/O **`3,748 → 179 ms` (20.9×)** |
| 3 | `5250f58` | Enabled by default | Batched hyper-connection read (11 → 4 HIP launches) + `gfx11` packed LDS WMMA | Hyper-conn **`1,781 → 718 ms` (2.5×)** |
| 4 | `4fb53e7` | `STRATA_Q4_HIPBLAS=1` / `STRATA_Q4_BAN_TOKENS` | `hipBLASLt` for Prefill Dense projections + GPU token-ban logit mask | Dense **`3,287 → 1,074 ms` (3.1×)**, 0 CJK leaks |
| 5 | `fbc904f` | `STRATA_Q4_MTP_HIPBLAS=1` | `hipBLASLt` (`gpu::blas_dense_f32`) for MTP Prefill Dense projections | 2K `prefill+mtp` **`7.20 → 6.52 s`** |
| 6 | `fb7e523` | `STRATA_Q4_GDN_WMMA=1` + `STRATA_Q4_MOE_TC_MODE=4` | `gfx11` wave32 chunked WMMA for 30L GDN recurrence + single-pass FP16 WMMA MoE | GDN **`1,314 → 218 ms` (6.0×)**, MoE **`1.45×`**, total **`4.69 s (426.2 tok/s)`** |
| 7 | `14bafa1` | `STRATA_Q4_NGRAM_HASH=1` + `STRATA_Q4_NGRAM_BUCKET=1` | O(1) incremental hash-indexed N-gram lookup + bucketed N-gram windows `{4, 5, 7, 11, 15}` | 256K lookup miss **`387 µs → 0.02 µs`**, decode **+3.8% to +4.3%** on 2K / code / 8K (code-edit up to **`49.4 tok/s`**), 100% `IDENTICAL` |
| 8 | `464a0de` | `STRATA_Q4_NGRAM_CHAIN=1` (`TRUST=3`; disable with `=0`) | MTP → N-gram hybrid chained drafts | Higher tokens/round on all 3 workloads, **+0.6–1.0%** on 2K / 8K |
| 9 | `fd88e1c` | `STRATA_Q4_THINK_TEMP=0.9` + `STRATA_Q4_ANSWER_TEMP=0.6` (launcher `-ThinkTemp` / `-AnswerTemp`; `-ThinkTemp 0` disables) | Dynamic Thinking/Answer Temperature Split (inspired by `@raspy135`): switches temperature at `</think>`, even mid-verify-window in speculative decoding; zero speed/VRAM overhead | Total reasoning tokens **`5,793 → 4,470` (-22.8%)** across 4 thinking problems (**`4/4` pass**), with MTP K=2 + N-gram + HIP graphs still active |
| 10 | `85fce81` | Automatic (HIP engine on Windows; `/v1/telemetry`) | Windows AMD iGPU live telemetry in the Strata Web UI dashboard (Monitor): **GPU load**, **VRAM**, **GPU temp** and **Power** via AMD ADL2, with Windows PDH (GPU Engine utilization / GPU Adapter Memory) and thermal-zone fallbacks for any field ADL2 leaves empty; the Monitor picks the ADL2 reader from the engine's `BUILD.json` backend | Live Radeon 890M readings instead of empty NVML fields; no PowerShell/subprocess polling, no effect on decode speed |

---

## Quick Setup & GUI Launcher

### Step 1 — Model files & folder layout

Download the model files from Hugging Face: **[strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)** and place them like this (paths used by `scripts/allyx/start_strata_qwen4.ps1`; edit `$Models` / `$Ple` at the top of the script to use other folders):

```text
C:\src\Strata\                                  <- this repository (engine build in dist\strata-windows-x64-hip\, venv in terminal\.venv\)
C:\llm\models\Qwen4-35B-A3B-Strata\
    Qwen4-35B-A3B-Compact.strata                (10.70 GiB, required)
    Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata   (required: updated MTP head from Qwen4 commit e45bb95 / Strata 0.2.29)
    Qwen4-35B-A3B-MTP.strata                    (357.8 MiB, fallback: original MTP head, used only if the file above is missing)
    tokenizer\                                  (required; converted\tokenizer\ is used first if present)
    Qwen4-35B-A3B-Loop.safetensors              (140.5 MiB, optional: only for -Loop)
    ban_tokens_zh.txt                           (optional; falls back to scripts\allyx\ban_tokens_zh.txt)
C:\llm\models\Qwen4-35B-A3B-GGUF\
    Qwen4-35B-A3B-engram-Q8_0.gguf_file         (20.26 GiB Q8_0 PLE/engram table, read from SSD)
```

If `Qwen4-35B-A3B-engram-Q8_0.gguf_file` is not there, the script uses `Qwen4-35B-A3B-PLE-Q8_0.gguf` (the Hugging Face file name) from `C:\llm\models\Qwen4-35B-A3B-Strata\` instead.

### Step 2 — One-command Desktop GUI Launcher

```powershell
cd C:\src\Strata
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\allyx\install_desktop_shortcut.ps1
# remote access over Tailscale instead of this PC only:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\allyx\install_desktop_shortcut.ps1 -BindHost <your-tailscale-ip>
```

This creates **`Qwen4 Launcher`** on your Desktop. Double-click it to open a touch-friendly WPF GUI (`scripts/allyx/Qwen4_Launcher.ps1`, no console window):

- **4 preset buttons**: `Server16G` (256K int8, default) / `Hybrid14G` (128K int8) / `Compact12G` (64K int8) / `Fast64K` (64K fp16, fastest)
- **Option toggles**: QuietGPU (`-QuietGPU -Force`), thinking/answer temperature split 0.9 → 0.6, Chinese-token ban, display-off after 3 min (`-DisplayOffMin 3`, **off by default**: once the display turns off, Windows caps the Ally X APU at ~15W; the system itself never sleeps while serving), Loop mode (`-Loop`)
- **Live status**: RUNNING / STOPPED badge, server & engine PIDs, APU temperature (refreshed every 2 s)
- **STOP** button (unloads the model and stops the server), **Open Web UI** and **Open log** buttons (log: `%TEMP%\strata_qwen4_launcher.log`)

By default the server listens on `127.0.0.1` (this PC only). For remote access, pass `-BindHost <your-tailscale-ip>` (tailnet only) or `-BindHost 0.0.0.0` (all network interfaces) to the installer, the launcher, or `start_strata_qwen4.ps1`.

### Step 3 — Open the browser dashboard

Open **http://127.0.0.1:8080/** (or `http://<your-tailscale-ip>:8080/` when using `-BindHost`) to chat and monitor live **Radeon 890M GPU load / VRAM / GPU temp / power** in the Strata Web UI dashboard (commit #10). The OpenAI-compatible API is served on the same port.

---

## Built-in VRAM/RAM Presets & Command-Line Launch

`scripts/allyx/start_strata_qwen4.ps1` includes 4 ready-to-use presets tailored to BIOS VRAM/RAM splits on 24GB handheld APUs:

| Preset | BIOS VRAM / RAM | Max Context | KV Cache / Pack | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **`Server16G`** (default) | 16GB / 8GB | **256K** (`262,144`) *320K verified* | `int8` / `NO_PACK=1` | Long-context & local LLM server |
| **`Hybrid14G`** | 14GB / 10GB | **128K** (`131,072`) | `int8` / `NO_PACK=1` | Extra Windows RAM headroom + 128K ctx |
| **`Compact12G`** | 12GB / 12GB (or 12GB dGPU) | **64K** (`65,536`) | `int8` / `NO_PACK=1` | 12GB VRAM GPUs / max system RAM |
| **`Fast64K`** | 16GB / 8GB | **64K** (`65,536`) | `fp16` / `Packed S8 ON` | Peak short/medium-context speed |

### Launch Commands (Windows PowerShell)

```powershell
# 16GB/8GB preset (256K / int8 KV)
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Server16G -QuietGPU

# 14GB/10GB preset (128K / int8 KV)
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Hybrid14G -QuietGPU

# 12GB/12GB or 12GB VRAM GPU preset (64K / int8 KV)
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Compact12G -QuietGPU

# 64K peak-speed preset (64K / fp16 KV)
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Fast64K -QuietGPU

# English / multilingual use (disable the Japanese-focused Chinese token ban)
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Server16G -QuietGPU -AllowChinese

# Optional Loop mode (2 passes by default; change with -LoopPasses N)
# Requires models\Qwen4-35B-A3B-Loop.safetensors (140.5 MiB)
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Server16G -Loop -QuietGPU
```

- `-QuietGPU` detects background apps competing for the Radeon 890M iGPU and automatically switches the Windows power plan to **Turbo** (restoring the previous plan on exit).
- `-ThinkTemp 0.9` / `-AnswerTemp 0.6` (default ON) sample `<think>...</think>` at 0.9 and the answer after `</think>` at 0.6 for sampled requests (`temperature > 0`); greedy requests are unchanged. Use `-ThinkTemp 0` to disable the split.
- Override any preset parameter directly with `-Ctx`, `-Kv`, or `-VramReserve` (e.g., `-Preset Server16G -Ctx 327680`).
- `-DisplayOffMin` now defaults to **`0`**: the AC display timeout is set to never (`powercfg /change monitor-timeout-ac 0`) and `SetThreadExecutionState(0x80000003)` (`ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED`) keeps the display awake, because on the Ally X Windows drops the APU to a **~15W TDP cap** as soon as the display turns off (decode slows down sharply; with the display on the APU keeps its full Turbo power budget). As a gentle burn-in guard the panel is dimmed to **5%** via `WmiMonitorBrightnessMethods` (silently skipped if unsupported) and restored on exit. `-DisplayOffMin N` (`N > 0`) brings back the old display-off behaviour.
- The launcher uses `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` (updated MTP head, Qwen4 commit `e45bb95` / Strata 0.2.29) and falls back to `Qwen4-35B-A3B-MTP.strata` if it is not present.
- `-Loop` / `-LoopPasses N` (opt-in) runs the model with loop passes (`--loop N --loop-file Qwen4-35B-A3B-Loop.safetensors --loop-coda auto`); MTP speculation and HIP graphs are disabled automatically.

**Loop mode A/B on Ally X (logic puzzle, `<think>` mode):** enabling `-Loop` (2 passes) lowers raw decode speed (**22.8 -> 13.4 tok/s**), but cut thinking/output tokens nearly in half (**1,241 -> 631 tok, -49.2%**), shortening pure generation time (**54.4 s -> 47.1 s**). Recommended as an opt-in for `<think>` reasoning; keep Loop **OFF** for normal chat and code editing (up to **50.1 tok/s**).

---

## 256K `int8` Long-Context Benchmark (Needle-in-a-Haystack)

Re-measured with the updated MTP head (`Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`, Qwen4 commit `e45bb95` / Strata 0.2.29) on `opt256k` (`Server16G`: 256K, `--kv int8`, all optimizations ON), display kept on (no 15W cap):

| Target Length | Prefill Speed | Decode Speed (new MTP) | Decode Speed (old MTP) | Needle Retrieval |
| :--- | :--- | :--- | :--- | :--- |
| 2K (1,851 tok) | **416 tok/s** | **16.3 tok/s** | 15.7 tok/s | **HIT** |
| 8K (7,095 tok) | **390 tok/s** | **17.4 tok/s** | 16.4 tok/s | **HIT** |
| 16K (14,090 tok) | **373 tok/s** | **25.9 tok/s** | 23.7 tok/s | **HIT** |
| 32K (28,073 tok) | **342 tok/s** | **25.0 tok/s** (**+15.7%**) | 21.6 tok/s | **HIT** |

**4/4 HIT**. `Hybrid14G` preset check (14GB/10GB, 128K, `--kv int8`) with the new MTP: **`24.0 tok/s`** decode (`83 tok/s` prefill on the short check prompt).

---

## 6-Domain Accuracy Comparison & Model Quantization Delta

### 1. Ally X Optimized (256K `int8`) vs Stock Baseline (64K `fp16`)

Measured on identical `Compact.strata` weights at `temperature=0.0` (repro script: `scripts/allyx/run_longctx_and_eval.py`):

| Domain | Ally X Opt (256K int8) | Baseline (64K fp16) | Prefill Speedup | Non-JIS CJK Leaks (Opt / Base) |
| :--- | :--- | :--- | :--- | :--- |
| Multi-step Math | **PASS** (`249.2` / `24.2 tok/s`) | **PASS** (`166.4` / `23.9 tok/s`) | **1.50×** | 0 / 0 |
| Logic Reasoning* | FAIL (`209.4` / `21.2 tok/s`) | FAIL (`157.0` / `18.1 tok/s`) | **1.33×** | 0 / 0 |
| Coding (Python) | **PASS** (`222.3` / `21.6 tok/s`) | **PASS** (`163.4` / `20.5 tok/s`) | **1.36×** | 0 / 0 |
| Long Doc QA (7.1K) | **PASS** (**`375.4`** / `18.9 s`) | **PASS** (`191.2` / `37.1 s`) | **1.96×** | 0 / 0 |
| Medical Domain (JP) | **PASS** (`162.8` / `15.7 tok/s`) | **PASS** (`141.6` / `14.7 tok/s`) | **1.15×** | **0 / 3 (`酮摄酮`)** |
| Strict JSON Output | **PASS** (`195.0` / `23.1 tok/s`) | **PASS** (`144.7` / `24.0 tok/s`) | **1.35×** | 0 / 0 |

*\*Both runs hit the 384-token generation cap during step-by-step explanation before printing the final answer line (not an optimization regression).*

#### Re-run with the updated MTP head (`opt256k`, **5/6 pass**)

`Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` (Qwen4 commit `e45bb95` / Strata 0.2.29); decode speed and MTP draft acceptance per domain:

| Domain (`id`) | Result | Decode Speed | MTP Acceptance |
| :--- | :--- | :--- | :--- |
| Multi-step Math (`math`) | **PASS** | **`24.5 tok/s`** | – |
| Logic Reasoning* (`logic`) | FAIL | `22.2 tok/s` | – |
| Coding (`coding`) | **PASS** | **`23.4 tok/s`** | 53% |
| Long Doc QA 8K (`needle_8k`) | **PASS** | `18.9 tok/s` | 40% |
| Medical Domain JP (`medical_ja`) | **PASS** | `16.9 tok/s` | 27% |
| Strict JSON Output (`json_strict`) | **PASS** | **`24.3 tok/s`** | 62% |

### 2. Model Quantization Delta (`Compact.strata` vs Original BF16)

Source: [strata-engine/Qwen4-35B-A3B-Strata README](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/raw/main/README.md) (36 prompts / 5,760 tokens):

| Variant | Size | Same Next Word | Top-5 Match | Sure-Word Change (`p≥90%`) | KL Drift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ultra | 28.08 GB | 97.622% | 100.000% | 0.04% | 0.0134 |
| Balanced | 22.64 GB | 96.788% | 99.983% | 0.13% | 0.0266 |
| **Compact (Ally X)** | **11.49 GB** | **89.288%** | **99.514%** | **3.69%** | **0.2131** |

---

## Hardware & Model Configuration

- **Device**: ROG Xbox Ally X (AMD Ryzen AI Z2 Extreme / Radeon 890M `gfx1150` RDNA 3.5 16 CUs / 24GB LPDDR5X-8000 / 1TB PCIe 4.0 NVMe SSD)
- **OS**: Windows 11 Home (Power Plan: Turbo)
- **Model Files**:
  - `Qwen4-35B-A3B-Compact.strata` (`10.70 GiB` — `2.11 GiB` trunk + `8.00 GiB` 10,240 experts)
  - `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` (updated MTP head, Qwen4 commit `e45bb95` / Strata 0.2.29; fallback: `Qwen4-35B-A3B-MTP.strata`, `357.8 MiB`)
  - `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`20.26 GiB` on SSD via Windows OS file cache)
- **Token Ban List (Optional)**: `scripts/allyx/ban_tokens_zh.txt` (22,248 non-JIS-X-0213 CJK + Chinese-only token IDs)

## License & Upstream

Forked from [Niko1221/Strata](https://github.com/Niko1221/Strata) under the original **MIT License** ([`LICENSE`](LICENSE)). See [`README_UPSTREAM.md`](README_UPSTREAM.md) for upstream build instructions and full architecture documentation.
