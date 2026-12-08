import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

STRATA = Path(r"C:\src\Strata")
DIST = STRATA / r"dist\strata-windows-x64-hip"
EXE = DIST / "strata-q4-lite.exe"
PY = STRATA / r"terminal\.venv\Scripts\python.exe"
SERVER = STRATA / r"terminal\serve\server.py"
MODELS = Path(r"C:\llm\models\Qwen4-35B-A3B-Strata")
MODEL = MODELS / "Qwen4-35B-A3B-Compact.strata"
MTP = MODELS / "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"  # updated MTP head (Qwen4 commit e45bb95 / Strata 0.2.29)
if not MTP.exists():
    MTP = MODELS / "Qwen4-35B-A3B-MTP.strata"  # fallback: original MTP head
PLE = Path(r"C:\llm\models\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-engram-Q8_0.gguf_file")
TOK = MODELS / "converted" / "tokenizer"
BAN = MODELS / "ban_tokens_zh.txt"
PORT = 18080
CFG_PATH = Path(r"C:\llm\eval_srv_cfg.json")
OUT_JSON = Path(r"C:\llm\eval_results.json")


def count_non_jis_cjk(text: str) -> list[str]:
    bad = []
    for ch in text:
        cp = ord(ch)
        if (0x3400 <= cp <= 0x4DBF) or (0x4E00 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF):
            try:
                ch.encode("euc_jisx0213")
            except UnicodeEncodeError:
                bad.append(ch)
    return bad


def start_server(mode_name: str, max_ctx: int, kv: str, extra_env: dict, extra_args: list[str]):
    env_cfg = {
        "STRATA_Q4_GRAPH": "1",
        "STRATA_Q4_NGRAM": "1",
        "PATH": f"{DIST}\\rocm\\bin;" + os.environ.get("PATH", ""),
    }
    env_cfg.update(extra_env)
    eng_args = [
        "--model", str(MODEL),
        "--ple-gguf", str(PLE),
        "--max-ctx", str(max_ctx),
        "--kv", kv,
        "--mtp", str(MTP),
        "--spec", "2",
    ] + extra_args
    cfg = {
        "exe": str(EXE),
        "args": eng_args,
        "cwd": str(DIST),
        "tokenizer": str(TOK),
        "model_name": f"Qwen4-{mode_name}",
        "env": env_cfg,
    }
    CFG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log_path = Path(rf"C:\llm\eval_srv_{mode_name}.log")
    lf = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [str(PY), str(SERVER), "--engine", "strata", "--config", str(CFG_PATH), "--port", str(PORT), "--no-api-key"],
        cwd=str(STRATA / r"terminal\serve"),
        stdout=lf,
        stderr=subprocess.STDOUT,
    )
    t0 = time.time()
    for _ in range(90):
        if proc.poll() is not None:
            lf.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"Server {mode_name} exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2) as r:
                if r.status == 200:
                    print(f"[{mode_name}] Server ready in {time.time()-t0:.1f}s (ctx={max_ctx}, kv={kv})", flush=True)
                    return proc, lf
        except Exception:
            time.sleep(1)
    stop_server(proc, lf)
    raise TimeoutError(f"Server {mode_name} timed out waiting for ready")


def stop_server(proc, lf):
    if proc and proc.poll() is None:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    if lf and not lf.closed:
        lf.close()
    time.sleep(3)


def chat(prompt: str, max_tokens: int = 512, enable_thinking: bool = False) -> dict:
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    elapsed = time.time() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "content": content,
        "reasoning": reasoning,
        "usage": usage,
        "timings": timings,
        "wall_s": round(elapsed, 2),
    }


def make_haystack(target_tokens: int, needle_code: str, needle_val: str) -> str:
    para = (
        "分散システムにおけるキャッシュ整合性プロトコルでは、各ノードがローカルメモリに保持する"
        "状態バージョンを論理クロックで管理し、ネットワーク分断時でも最終的一貫性を保証する。"
        "また、NVMe SSD を用いた外部テーブル参照では、OS のページキャッシュと非同期 I/O を併用"
        "することでランダムアクセス遅延を大幅に削減できる。\n"
    )
    # ~100 tokens per para
    n_paras = max(10, target_tokens // 105)
    mid = n_paras // 2
    parts = []
    for i in range(n_paras):
        parts.append(f"[セクション {i+1:03d}] " + para)
        if i == mid:
            parts.append(
                f"【重要記録】極秘プロジェクトコードは「{needle_code}」であり、"
                f"最終計測された基準温度は「{needle_val}度」と正式に確定した。\n"
            )
    body = "".join(parts)
    return (
        body
        + "\n上の文書から【重要記録】に記載された「極秘プロジェクトコード」と「基準温度」だけを"
        + "1行で正確に答えてください。余計な説明は不要です。"
    )


def main():
    results = {"preset_checks": {}, "long_context": [], "domain_eval": {}}

    # 1) Verify Hybrid14G preset (emulated 14GB BIOS = ~16.4 GiB HIP cap via --vram-cap-mib 16800, 128K, --kv int8)
    print("=== [1/3] Verifying Hybrid14G (14GB/10GB emulated, 128K, --kv int8) ===", flush=True)
    proc, lf = start_server(
        "hybrid14g", 131072, "int8",
        {
            "STRATA_Q4_HIPBLAS": "1",
            "STRATA_Q4_MTP_HIPBLAS": "1",
            "STRATA_Q4_GDN_WMMA": "1",
            "STRATA_Q4_MOE_TC_MODE": "4",
            "STRATA_Q4_NO_PACK": "1",
            "STRATA_Q4_BAN_TOKENS": str(BAN),
        },
        ["--vram-cap-mib", "16800", "--vram-reserve", "1600"],
    )
    try:
        r = chat("2+3*4の答えを数字だけで答えてください。", max_tokens=64)
        results["preset_checks"]["Hybrid14G_128K_int8"] = {
            "ok": True,
            "reply": r["content"].strip(),
            "timings": r["timings"],
        }
        print("  Hybrid14G 128K int8 reply:", r["content"].strip(), r["timings"], flush=True)
    finally:
        stop_server(proc, lf)

    # 2) Long-context benchmark on Server16G (256K, --kv int8, all opts ON)
    print("=== [2/3] Long-context benchmark (Server16G: 256K, --kv int8, all opts ON) ===", flush=True)
    proc, lf = start_server(
        "opt256k", 262144, "int8",
        {
            "STRATA_Q4_HIPBLAS": "1",
            "STRATA_Q4_MTP_HIPBLAS": "1",
            "STRATA_Q4_GDN_WMMA": "1",
            "STRATA_Q4_MOE_TC_MODE": "4",
            "STRATA_Q4_NO_PACK": "1",
            "STRATA_Q4_BAN_TOKENS": str(BAN),
        },
        ["--vram-reserve", "1600"],
    )
    try:
        # Warmup
        chat("こんにちは。一言で挨拶してください。", max_tokens=32)
        for tgt, code, val in [
            (2000,  "ORION-2K-714",  "42.7"),
            (8000,  "VEGA-8K-903",   "68.4"),
            (16000, "SIRIUS-16K-552","91.2"),
            (32000, "ALTAIR-32K-388","17.5"),
        ]:
            p = make_haystack(tgt, code, val)
            r = chat(p, max_tokens=64)
            hit = (code in r["content"]) and (val in r["content"])
            entry = {
                "target_tok": tgt,
                "prompt_tokens": r["usage"].get("prompt_tokens"),
                "completion_tokens": r["usage"].get("completion_tokens"),
                "timings": r["timings"],
                "wall_s": r["wall_s"],
                "needle_hit": hit,
                "reply": r["content"].strip()[:160],
            }
            results["long_context"].append(entry)
            print(f"  LongCtx ~{tgt}: pt={entry['prompt_tokens']} hit={hit} timings={entry['timings']} reply={entry['reply']}", flush=True)

        # Also run 6-domain eval on Mode B (Optimized 256K int8) while server is up!
        print("=== [3A/3] Domain Eval: Ally X Optimized (256K int8 + all opts + ban_zh) ===", flush=True)
        eval_prompts = build_eval_prompts()
        results["domain_eval"]["optimized"] = run_eval_suite(eval_prompts)
    finally:
        stop_server(proc, lf)

    # 3B) Run same 6-domain eval on Mode A (Standard baseline: 64K fp16, opts OFF, ban OFF)
    print("=== [3B/3] Domain Eval: Standard Baseline (64K fp16, opts OFF, ban OFF) ===", flush=True)
    proc, lf = start_server(
        "baseline64k", 65536, "fp16",
        {
            "STRATA_Q4_HIPBLAS": "0",
            "STRATA_Q4_MTP_HIPBLAS": "0",
            "STRATA_Q4_GDN_WMMA": "0",
            "STRATA_Q4_MOE_TC_MODE": "0",
        },
        [],
    )
    try:
        chat("こんにちは。一言で挨拶してください。", max_tokens=32)
        eval_prompts = build_eval_prompts()
        results["domain_eval"]["baseline"] = run_eval_suite(eval_prompts)
    finally:
        stop_server(proc, lf)

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EVAL_ALL_DONE ->", OUT_JSON, flush=True)


def build_eval_prompts():
    return [
        {
            "id": "math",
            "name": "数学・多段階計算",
            "prompt": (
                "ある工場では製品Aを1個作るのに材料を3kg使い、利益は1,200円です。"
                "製品Bは材料を5kg使い、利益は2,300円です。材料がちょうど51kgあり、"
                "AとBを合わせて13個作るとき、製品Aと製品Bの個数と合計利益をそれぞれ正確に計算して答えてください。"
                "最後に必ず「答え: A=○個, B=○個, 合計利益=○○円」の形式で書いてください。"
            ),
            "max_tokens": 384,
            "check": lambda s: ("7" in s and "6" in s and ("22,200" in s or "22200" in s)),
        },
        {
            "id": "logic",
            "name": "論理推論",
            "prompt": (
                "A、B、Cの3人のうち、1人だけが常に本当のことを言い、他の2人は常に嘘をつきます。\n"
                "A「私は本当のことを言っている」\n"
                "B「Aは嘘をついている」\n"
                "C「Bは嘘をついている」\n"
                "本当のことを言っているのは誰ですか？理由を簡潔に述べ、最後に「答え: X」と明記してください。"
            ),
            "max_tokens": 384,
            "check": lambda s: bool(re.search(r"答え\s*[:：]\s*B", s)),
        },
        {
            "id": "coding",
            "name": "コーディング(Python)",
            "prompt": (
                "Pythonで、重なり合う区間をマージする関数 `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
                "を書いてください。入力が空リストの場合や1要素の場合も正しく処理し、時間計算量と空間計算量も簡潔に説明してください。"
                "例: [[1,3],[2,6],[8,10],[15,18]] -> [[1,6],[8,10],[15,18]]"
            ),
            "max_tokens": 450,
            "check": lambda s: ("def merge_intervals" in s and "sort" in s and ("O(n log n)" in s or "O(N log N)" in s or "O(nlogn)" in s)),
        },
        {
            "id": "needle_8k",
            "name": "日本語長文読解(8K)",
            "prompt": make_haystack(8000, "KAGUYA-8K-419", "73.8"),
            "max_tokens": 64,
            "check": lambda s: ("KAGUYA-8K-419" in s and "73.8" in s),
        },
        {
            "id": "medical_ja",
            "name": "医療専門解説(日本語品質)",
            "prompt": (
                "2型糖尿病治療におけるSGLT2阻害薬の作用機序、心腎保護効果、および服用時に注意すべき副作用（3つ以上）を、"
                "自然な日本語で300〜450字程度に分かりやすくまとめてください。"
            ),
            "max_tokens": 512,
            "check": lambda s: ("尿" in s and ("ケトアシドーシス" in s or "脱水" in s or "尿路" in s)),
        },
        {
            "id": "json_strict",
            "name": "構造化出力(JSON厳密)",
            "prompt": (
                "以下の仕様を厳密に満たすJSONオブジェクトのみを出力してください（マークダウンの```や前置きは一切不要）：\n"
                "- キー: \"device\" (文字列 \"ROG Xbox Ally X\"), \"vram_gb\" (整数 16), \"features\" (要素数3の文字列配列), \"ready\" (真偽値 true)"
            ),
            "max_tokens": 200,
            "check": lambda s: _check_json(s),
        },
    ]


def _check_json(s: str) -> bool:
    t = s.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", t).strip()
    try:
        obj = json.loads(t)
        return (
            isinstance(obj, dict)
            and obj.get("device") == "ROG Xbox Ally X"
            and obj.get("vram_gb") == 16
            and isinstance(obj.get("features"), list)
            and len(obj.get("features")) == 3
            and obj.get("ready") is True
        )
    except Exception:
        return False


def run_eval_suite(prompts):
    out = []
    for item in prompts:
        r = chat(item["prompt"], max_tokens=item["max_tokens"])
        txt = r["content"]
        ok = bool(item["check"](txt))
        non_jis = count_non_jis_cjk(txt)
        rec = {
            "id": item["id"],
            "name": item["name"],
            "pass": ok,
            "non_jis_count": len(non_jis),
            "non_jis_sample": "".join(non_jis[:10]),
            "timings": r["timings"],
            "wall_s": r["wall_s"],
            "reply_preview": txt.strip()[:220],
        }
        out.append(rec)
        print(f"  [{item['id']}] pass={ok} non_jis={len(non_jis)} timings={r['timings']}", flush=True)
    return out


if __name__ == "__main__":
    main()
