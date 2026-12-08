# Strata for ROG Xbox Ally X (Radeon 890M / gfx1150) — Qwen4-35B-A3B Optimization

<p align="center"><a href="README.md">English</a> | <b>日本語</b> | <a href="README_UPSTREAM.md">Upstream README</a></p>

![Qwen4-35B-A3B on ROG Xbox Ally X](docs/images/hero_allyx_qwen4.jpg)

**ROG Xbox Ally X（Ryzen AI Z2 Extreme / Radeon 890M `gfx1150` / 24GB LPDDR5X-8000）** 上で、35B MoE + 20B PLE + 2B MTP 構成の **Qwen4-35B-A3B** を実用的な速度と長文コンテクストで動かすための AMD HIP 最適化フォークです。

- **2K Prefill + MTP**: **`426.2 tok/s`**（`4.69 s` — `llama.cpp` Vulkan 比 **5.9×**、初期 `strata-q4-lite` 比 **2.7×**）
- **コード編集 Decode**: **`50.1 tok/s`**（ピーク **`50.25 tok/s`**、3 回連続 50 tok/s 超: `50.25 / 50.14 / 50.03 tok/s`、greedy 100% `IDENTICAL`。従来 `45.8 tok/s` — N-gram + MTP K=2 ハイブリッド投機に O(1) ハッシュ索引・バケット窓を追加し、固定上限 N-gram チューニング（`STRATA_Q4_NGRAM_ADAPT=0`、`STRATA_Q4_NGRAM_DRAFT=7`、`STRATA_Q4_NGRAM_CHAIN=0`）を `start_strata_qwen4.ps1` に組み込み、完全ロスレス）
- **長文コンテクスト**: **`256K` 常用プリセット / 最大 `320K` 起動検証済**（`--kv int8`・全 10,240 エキスパート VRAM 常駐、28K 入力でも Prefill `342 tok/s` / Decode `25.0 tok/s`（新 MTP）・Needle 正答率 **4/4 = 100%**）
- **日本語品質**: GPU ロジットマスク（22,248 トークン）で非 JIS 簡体字混入を **0 文字** に抑制（速度低下約 `0.1%`）
- **精度劣化ゼロ**: 標準 64K `fp16`（最適化 OFF）との 6 分野比較で推論精度一致（**5/6 vs 5/6**、8K Prefill **1.96× 高速化**）

---

## ベンチマーク結果

### 1. 速度最適化の推移（64K ctx・Greedy `temp=0.0`）

![Speed Optimization Benchmark](docs/images/benchmark_speed_card.png)

### 2. 256K `int8` 長文ベンチマーク & 6分野推論精度検証

![Long-Context & 6-Domain Eval](docs/images/benchmark_longctx_eval_card.png)

### 3. 30分間連続サーマル＆推論速度検証

![30-Minute Sustained Thermal & Throughput Test](docs/images/benchmark_30min_thermal_card.png)

- **負荷条件**: **30.7 分間**の連続生成（**49,051 トークン**・新規生成／コード編集を交互に 7 フェーズ・エラー 0）、AC 給電 + Turbo、`Server16G` プリセット（256K `int8`）
- **温度**: 初期ピーク `86.9°C` の後、**`79.0°C`** で安定
- **サーマルスロットリング**: 新規生成 Decode が開始直後 vs 25 分後で **`24.9 → 24.3 tok/s`（`-2.4%`）** — 速度低下はほぼなし
- **最終フェーズ（25〜30 分・9.7K トークンのコード編集）**: Prefill **`350.5 tok/s`** / Decode **`33.1 tok/s`**

---

## 標準 `strata-q4-lite` からの 10 の改良（エンジン最適化はすべて greedy 出力で完全ロスレス検証済、#9 はサンプリング時のみ作用、#10 はサーバー側テレメトリ）

| # | コミット | 環境変数 / 設定 | 内容 | 効果（実測） |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `c77f1aa` | `STRATA_Q4_NGRAM=1` | ロスレス N-gram / プロンプト参照ドラフタを MTP K=2 と連結 | コード編集 Decode **`45.8 tok/s`**（最大 `47.6 tok/s`） |
| 2 | `d07ea21` | デフォルト有効 / `STRATA_Q4_PROFILE=1` | Windows OS ファイルキャッシュ経由の Q8_0 PLE SSD 読込 + 詳細プロファイラ | 2K PLE I/O **`3,748 → 179 ms`（20.9×）** |
| 3 | `5250f58` | デフォルト有効 | Hyper-connection 読込を 11→4 HIP launch に統合 + `gfx11` packed LDS WMMA | Hyper-conn **`1,781 → 718 ms`（2.5×）** |
| 4 | `4fb53e7` | `STRATA_Q4_HIPBLAS=1` / `STRATA_Q4_BAN_TOKENS` | Prefill Dense 射影の `hipBLASLt` 化 + GPU 簡体字ロジットマスク（22,248 ID） | Dense **`3,287 → 1,074 ms`（3.1×）**・簡体字 **0 文字** |
| 5 | `fbc904f` | `STRATA_Q4_MTP_HIPBLAS=1` | MTP Prefill Dense 射影にも `hipBLASLt`（`gpu::blas_dense_f32`）を適用 | 2K `prefill+mtp` **`7.20 → 6.52 s`** |
| 6 | `fb7e523` | `STRATA_Q4_GDN_WMMA=1` + `STRATA_Q4_MOE_TC_MODE=4` | 30層 GDN recurrence を `gfx11` wave32 チャンク WMMA 化 + MoE 単一パス FP16 WMMA | GDN **`1,314 → 218 ms`（6.0×）**・MoE **`1.45×`**・総計 **`4.69 s (426.2 tok/s)`** |
| 7 | `14bafa1` | `STRATA_Q4_NGRAM_HASH=1` + `STRATA_Q4_NGRAM_BUCKET=1` | N-gram 検索を O(1) インクリメンタルハッシュ索引化 + バケット窓 `{4, 5, 7, 11, 15}` | 256K 検索ミス **`387 µs → 0.02 µs`**、2K / コード / 8K で Decode **+3.8〜+4.3%**（コード編集 最大 **`49.4 tok/s`**）、100% `IDENTICAL` |
| 8 | `464a0de` | `STRATA_Q4_NGRAM_CHAIN=1`（`TRUST=3`、`=0` で無効化） | MTP → N-gram ハイブリッド連結ドラフト | 3 種すべてのワークロードで 1 ラウンドあたりの採択トークン数が増加、2K / 8K で **+0.6〜1.0%** |
| 9 | `fd88e1c` | `STRATA_Q4_THINK_TEMP=0.9` + `STRATA_Q4_ANSWER_TEMP=0.6`（起動スクリプトの `-ThinkTemp` / `-AnswerTemp`、`-ThinkTemp 0` で無効化） | 思考／回答の動的温度切り替え（`@raspy135` 氏のアイデアに着想）: `</think>` の時点で温度を切り替え（投機デコードの verify ウィンドウ途中でも対応）、速度・VRAM のオーバーヘッドなし | 思考問題 4 問の合計推論トークン **`5,793 → 4,470`（-22.8%）**、**`4/4` 正解**、MTP K=2 + N-gram + HIP グラフは有効のまま |
| 10 | `85fce81` | 自動（Windows の HIP エンジン、`/v1/telemetry`） | Strata Web UI ダッシュボード（Monitor）に Windows AMD iGPU のライブテレメトリを表示: **GPU 負荷**・**VRAM**・**GPU 温度**・**消費電力** を AMD ADL2 で取得し、ADL2 が返さない項目は Windows PDH（GPU Engine 使用率 / GPU Adapter Memory）とサーマルゾーンで補完。エンジンの `BUILD.json` の backend から ADL2 リーダーを自動選択 | NVML の空欄だった Radeon 890M の実測値をリアルタイム表示。PowerShell／サブプロセスによるポーリングなし、Decode 速度への影響なし |

※ すべての最適化で 2K / LRU / コード編集プロンプトの greedy 出力（`temp=0.0`）が **64/64 トークン完全一致（IDENTICAL）** することを確認済みです。

---

## かんたんセットアップ & GUI ランチャー

### 手順 1 — モデルファイルとフォルダ構成

Hugging Face **[strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)** からモデルをダウンロードし、次のように配置します（`scripts/allyx/start_strata_qwen4.ps1` が参照するパス。別の場所を使う場合はスクリプト冒頭の `$Models` / `$Ple` を編集）。

```text
C:\src\Strata\                                  <- このリポジトリ（エンジンは dist\strata-windows-x64-hip\、venv は terminal\.venv\）
C:\llm\models\Qwen4-35B-A3B-Strata\
    Qwen4-35B-A3B-Compact.strata                （10.70 GiB・必須）
    Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata   （必須: Qwen4 コミット e45bb95 / Strata 0.2.29 の新 MTP ヘッド）
    Qwen4-35B-A3B-MTP.strata                    （357.8 MiB・フォールバック: 上のファイルが無い場合のみ使用する旧 MTP）
    tokenizer\                                  （必須。converted\tokenizer\ があればそちらを優先）
    Qwen4-35B-A3B-Loop.safetensors              （140.5 MiB・任意: -Loop 使用時のみ）
    ban_tokens_zh.txt                           （任意。無ければ scripts\allyx\ban_tokens_zh.txt を使用）
C:\llm\models\Qwen4-35B-A3B-GGUF\
    Qwen4-35B-A3B-engram-Q8_0.gguf_file         （20.26 GiB の Q8_0 PLE/engram テーブル・SSD から読込）
```

`Qwen4-35B-A3B-engram-Q8_0.gguf_file` が無い場合は、`C:\llm\models\Qwen4-35B-A3B-Strata\` に置いた `Qwen4-35B-A3B-PLE-Q8_0.gguf`（Hugging Face 上のファイル名）を自動的に使います。

### 手順 2 — コマンド 1 つでデスクトップ GUI ランチャーを作成

```powershell
cd C:\src\Strata
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\allyx\install_desktop_shortcut.ps1
# この PC だけでなく Tailscale 経由でリモート接続する場合:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\allyx\install_desktop_shortcut.ps1 -BindHost <あなたの Tailscale IP>
```

デスクトップに **`Qwen4 Launcher`** ができます。ダブルクリックすると、タッチ操作向けの WPF GUI（`scripts/allyx/Qwen4_Launcher.ps1`、コンソール窓なし）が開きます。

- **4 つのプリセットボタン**: `Server16G`（256K int8・既定）/ `Hybrid14G`（128K int8）/ `Compact12G`（64K int8）/ `Fast64K`（64K fp16・最速）
- **オプション切替**: QuietGPU（`-QuietGPU -Force`）、思考／回答の温度切替 0.9 → 0.6、簡体字 BAN、3 分で画面オフ（`-DisplayOffMin 3`、**既定はオフ**: 画面が消えると Windows が Ally X の APU を約 15W に制限するため。サーバー稼働中はシステム自体はスリープしません）、Loop モード（`-Loop`）
- **ライブ状態表示**: 稼働中／停止中バッジ、サーバー・エンジンの PID、APU 温度（2 秒ごとに更新）
- **停止（STOP）** ボタン（モデルをアンロードしてサーバーを停止）、**Web UI を開く**・**ログを開く** ボタン（ログ: `%TEMP%\strata_qwen4_launcher.log`）

既定ではサーバーは `127.0.0.1`（この PC のみ）で待ち受けます。リモートから使う場合は、インストーラ・ランチャー・`start_strata_qwen4.ps1` のいずれかに `-BindHost <あなたの Tailscale IP>`（tailnet 内のみ）または `-BindHost 0.0.0.0`（全ネットワーク）を指定してください。

### 手順 3 — ブラウザでダッシュボードを開く

**http://127.0.0.1:8080/**（`-BindHost` 指定時は `http://<あなたの Tailscale IP>:8080/`）を開くと、Strata Web UI でチャットしながら **Radeon 890M の GPU 負荷 / VRAM / GPU 温度 / 消費電力** をリアルタイムで確認できます（改良 #10）。OpenAI 互換 API も同じポートで提供されます。

---

## 4 種類の VRAM/RAM プリセットとコマンドライン起動

`scripts/allyx/start_strata_qwen4.ps1` に、BIOS の VRAM 割り当て設定（16GB/8GB・14GB/10GB・12GB/12GB）や 12GB GPU に合わせた 4 つのプリセットを用意しています。

| プリセット | 推奨 VRAM / RAM | コンテクスト上限 | KV キャッシュ / Pack | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| **`Server16G`**（既定） | 16GB / 8GB | **256K** (`262,144`) ※320K 可 | `int8` / `NO_PACK=1` | 長文読解・ローカル LLM サーバー常用 |
| **`Hybrid14G`** | 14GB / 10GB | **128K** (`131,072`) | `int8` / `NO_PACK=1` | Windows RAM に余裕を持たせつつ 128K 対応 |
| **`Compact12G`** | 12GB / 12GB（または12GB GPU） | **64K** (`65,536`) | `int8` / `NO_PACK=1` | 12GB VRAM GPU・RAM重視運用 |
| **`Fast64K`** | 16GB / 8GB | **64K** (`65,536`) | `fp16` / `Packed S8 ON` | 64K 以内の短〜中文でピーク速度重視 |

### 起動コマンド（Windows PowerShell）

```powershell
# 16GB/8GB プリセット（256K / int8 KV）
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Server16G -QuietGPU

# 14GB/10GB プリセット（128K / int8 KV）
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Hybrid14G -QuietGPU

# 12GB/12GB または 12GB VRAM GPU プリセット（64K / int8 KV）
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Compact12G -QuietGPU

# 64K 最速プリセット（64K / fp16 KV）
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Fast64K -QuietGPU

# オプション: Loop モード（既定 2 パス、-LoopPasses N で変更）
# models\Qwen4-35B-A3B-Loop.safetensors（140.5 MiB）が必要
.\scripts\allyx\start_strata_qwen4.ps1 -Preset Server16G -Loop -QuietGPU
```

- `-QuietGPU` を付けると、iGPU とメモリを取り合う常駐アプリを検出し、Windows 電源プランを自動的に **Turbo** へ切り替えます（終了時に元のプランへ復元）。
- 簡体字抑制をオフにしたい場合は `-AllowChinese` を指定してください。
- `-ThinkTemp 0.9` / `-AnswerTemp 0.6`（既定で有効）は、サンプリング時（`temperature > 0`）に `<think>...</think>` 内を温度 0.9、`</think>` 以降の回答を温度 0.6 で生成します。greedy リクエストは変化しません。`-ThinkTemp 0` で無効化できます。
- `-DisplayOffMin` の既定値は **`0`** になりました。AC の画面オフを「なし」（`powercfg /change monitor-timeout-ac 0`）にし、`SetThreadExecutionState(0x80000003)`（`ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED`）で画面を点けたままにします。Ally X では画面がオフになった時点で Windows が APU を **約 15W の TDP 上限**に落とし、Decode が大きく低下するためです（画面オン中は Turbo の電力枠を維持）。焼き付き対策として `WmiMonitorBrightnessMethods` で輝度を **5%** に下げ（非対応環境では何もしません）、終了時に元へ戻します。`-DisplayOffMin N`（`N > 0`）で従来の画面オフ動作に戻せます。
- MTP ヘッドは `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`（Qwen4 コミット `e45bb95` / Strata 0.2.29）を使い、無い場合は `Qwen4-35B-A3B-MTP.strata` にフォールバックします。
- `-Loop` / `-LoopPasses N`（任意）はループパスを有効化します（`--loop N --loop-file Qwen4-35B-A3B-Loop.safetensors --loop-coda auto`）。MTP 投機デコードと HIP グラフは自動的に無効になります。

**Ally X での Loop モード A/B（論理パズル・`<think>` モード）:** `-Loop`（2 パス）を有効にすると生の decode 速度は下がる（**22.8 → 13.4 tok/s**）一方、思考／出力トークンがほぼ半減（**1,241 → 631 tok、-49.2%**）し、純粋な生成時間は短縮されました（**54.4 秒 → 47.1 秒**）。`<think>` 推論向けのオプトインとして推奨し、通常の対話やコード編集では Loop を **OFF**（最大 **50.1 tok/s**）のままにしてください。

---

## 256K `int8` 長文ベンチマーク（Needle-in-a-Haystack）

新 MTP ヘッド（`Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`、Qwen4 コミット `e45bb95` / Strata 0.2.29）で `opt256k`（`Server16G`: 256K・`--kv int8`・全最適化 ON）を再計測。画面オンのまま（15W 制限なし）：

| 目標長 | Prefill 速度 | Decode 速度（新 MTP） | Decode 速度（旧 MTP） | Needle 正答 |
| :--- | :--- | :--- | :--- | :--- |
| 2K (1,851 tok) | **416 tok/s** | **16.3 tok/s** | 15.7 tok/s | 正解 |
| 8K (7,095 tok) | **390 tok/s** | **17.4 tok/s** | 16.4 tok/s | 正解 |
| 16K (14,090 tok) | **373 tok/s** | **25.9 tok/s** | 23.7 tok/s | 正解 |
| 32K (28,073 tok) | **342 tok/s** | **25.0 tok/s**（**+15.7%**） | 21.6 tok/s | 正解 |

**4/4 正解**。`Hybrid14G` プリセット（14GB/10GB・128K・`--kv int8`）も新 MTP で動作確認: Decode **`24.0 tok/s`**（短い確認プロンプトで Prefill `83 tok/s`）。

---

## 6 分野推論精度検証 & モデル量子化差

### 1. Ally X 最適化（256K `int8`）vs 標準ベースライン（64K `fp16`）

同一モデル（`Compact.strata`）・`temperature=0.0` での実測比較（再現スクリプト：`scripts/allyx/run_longctx_and_eval.py`）：

| 分野 | Ally X 最適化 (256K int8) | 標準ベースライン (64K fp16) | Prefill 速度比 | 非 JIS 簡体字 (最適化 / 標準) |
| :--- | :--- | :--- | :--- | :--- |
| 数学・多段階計算 | **PASS** (`249.2` / `24.2 tok/s`) | **PASS** (`166.4` / `23.9 tok/s`) | **1.50×** | 0 / 0 |
| 論理推論※ | FAIL (`209.4` / `21.2 tok/s`) | FAIL (`157.0` / `18.1 tok/s`) | **1.33×** | 0 / 0 |
| コーディング (Python) | **PASS** (`222.3` / `21.6 tok/s`) | **PASS** (`163.4` / `20.5 tok/s`) | **1.36×** | 0 / 0 |
| 日本語長文読解 (7.1K) | **PASS** (**`375.4`** / `18.9 s`) | **PASS** (`191.2` / `37.1 s`) | **1.96×** | 0 / 0 |
| 医療専門解説 (SGLT2) | **PASS** (`162.8` / `15.7 tok/s`) | **PASS** (`141.6` / `14.7 tok/s`) | **1.15×** | **0 / 3 (`酮摄酮`)** |
| 構造化出力 (JSON厳密) | **PASS** (`195.0` / `23.1 tok/s`) | **PASS** (`144.7` / `24.0 tok/s`) | **1.35×** | 0 / 0 |

※ 論理推論は双方とも丁寧な解説が `max_tokens=384` 上限に到達し途中打ち切りになったための FAIL であり、最適化による劣化ではありません。

#### 新 MTP ヘッドでの再計測（`opt256k`、**5/6 PASS**）

`Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`（Qwen4 コミット `e45bb95` / Strata 0.2.29）での分野別 Decode 速度と MTP ドラフト採択率：

| 分野（`id`） | 結果 | Decode 速度 | MTP 採択率 |
| :--- | :--- | :--- | :--- |
| 数学・多段階計算（`math`） | **PASS** | **`24.5 tok/s`** | – |
| 論理推論※（`logic`） | FAIL | `22.2 tok/s` | – |
| コーディング（`coding`） | **PASS** | **`23.4 tok/s`** | 53% |
| 日本語長文読解 8K（`needle_8k`） | **PASS** | `18.9 tok/s` | 40% |
| 医療専門解説（`medical_ja`） | **PASS** | `16.9 tok/s` | 27% |
| 構造化出力 JSON 厳密（`json_strict`） | **PASS** | **`24.3 tok/s`** | 62% |

### 2. モデル量子化（`Compact.strata` vs BF16 標準）による精度差

出典：[strata-engine/Qwen4-35B-A3B-Strata README](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/raw/main/README.md)（36 プロンプト / 5,760 トークン）

| モデル版 | サイズ | 次トークン一致率 | Top-5 一致率 | 高確信語(`p≥90%`)変動 | KL ドリフト |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ultra | 28.08 GB | 97.622% | 100.000% | 0.04% | 0.0134 |
| Balanced | 22.64 GB | 96.788% | 99.983% | 0.13% | 0.0266 |
| **Compact (Ally X)** | **11.49 GB** | **89.288%** | **99.514%** | **3.69%** | **0.2131** |

---

## 検証環境 & モデル構成

- **ハードウェア**: ROG Xbox Ally X（AMD Ryzen AI Z2 Extreme / Radeon 890M `gfx1150` RDNA 3.5 16 CUs / 24GB LPDDR5X-8000 / 1TB PCIe 4.0 NVMe SSD）
- **OS**: Windows 11 Home（電源プラン: Turbo）
- **モデル**:
  - `Qwen4-35B-A3B-Compact.strata`（`10.70 GiB` — Trunk `2.11 GiB` + 10,240 Experts `8.00 GiB`）
  - `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`（新 MTP ヘッド、Qwen4 コミット `e45bb95` / Strata 0.2.29。フォールバック: `Qwen4-35B-A3B-MTP.strata`、`357.8 MiB`）
  - `Qwen4-35B-A3B-engram-Q8_0.gguf_file`（`20.26 GiB` — SSD 上・OS ファイルキャッシュ経由）
- **日本語簡体字抑制リスト**: `scripts/allyx/ban_tokens_zh.txt`（JIS X 0213 外 CJK + 中国語固有表現 22,248 トークン）

## 謝辞・ライセンス

本リポジトリは [Niko1221/Strata](https://github.com/Niko1221/Strata) をベースにしたフォークであり、元の **MIT License**（[`LICENSE`](LICENSE)）を継承しています。上流のビルド手順・全体ドキュメントは [`README_UPSTREAM.md`](README_UPSTREAM.md) を参照してください。
