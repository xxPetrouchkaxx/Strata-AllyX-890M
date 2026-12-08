<#
  start_strata_qwen4.ps1 - Qwen4-35B-A3B Compact on strata-q4-lite (HIP, Radeon 890M gfx1150), OpenAI-compatible API on port 8080.

  Speed settings baked in:
    STRATA_Q4_GRAPH=1   HIP graphs (needed by the MTP verify windows)
    --mtp ... --spec 2  MTP drafter, 2 drafts per round
    STRATA_Q4_NGRAM=1   n-gram / prompt-lookup drafter chained with MTP (lossless; big win on code edits / quoting the prompt)
    STRATA_Q4_HIPBLAS=1 prompt (prefill) dense projections through hipBLASLt (2K prefill 8.5 -> 6.1 s; 0 = old kernels)
    STRATA_Q4_MOE_TC_MODE=4 single-pass fp16 WMMA for prefill MoE routed experts (with gfx11 WMMA GDN + MTP hipBLASLt: 2K prefill+mtp 7.20 -> 4.69 s / 426 tok/s)
    STRATA_Q4_BAN_TOKENS=<ban_tokens_zh.txt>
                        Japanese-safe Chinese suppression: 22,248 token ids (non-JIS-X-0213 CJK + Chinese-only particles/phrases)
                        get logit -1e30 right after the lm_head (decode, verify windows, MTP drafts). -AllowChinese turns it off.

  Presets (-Preset):
    Server16G (default) 16GB VRAM / 8GB RAM:  256K ctx (262,144), --kv int8, STRATA_Q4_NO_PACK=1, --vram-reserve 1600
    Hybrid14G           14GB VRAM / 10GB RAM: 128K ctx (131,072), --kv int8, STRATA_Q4_NO_PACK=1, --vram-reserve 1600
    Compact12G          12GB VRAM / 12GB RAM (or 12GB dGPU): 64K ctx (65,536), --kv int8, STRATA_Q4_NO_PACK=1, --vram-reserve 1024
    Fast64K             16GB VRAM short/med:   64K ctx (65,536),  --kv fp16, packed S8 ON (peak speed)

  Usage:
    .\start_strata_qwen4.ps1                       # Server16G preset (256K int8)
    .\start_strata_qwen4.ps1 -Preset Hybrid14G     # Hybrid14G preset (128K int8)
    .\start_strata_qwen4.ps1 -Preset Compact12G    # Compact12G preset (64K int8, 12GB VRAM)
    .\start_strata_qwen4.ps1 -Preset Fast64K       # Fast64K preset (64K fp16)
    .\start_strata_qwen4.ps1 -QuietGPU             # #1 GPU contention guard: list GPU-heavy apps, offer to close them, switch to the Turbo power plan
    .\start_strata_qwen4.ps1 -QuietGPU -Force      # ... close them without asking
    .\start_strata_qwen4.ps1 -NoNgram -Port 8081   # MTP only, other port
    .\start_strata_qwen4.ps1 -BindHost 127.0.0.1   # this PC only (default)
    .\start_strata_qwen4.ps1 -BindHost 100.x.y.z   # your Tailscale IP = tailnet only (0.0.0.0 = all NICs)
    .\start_strata_qwen4.ps1 -AllowChinese         # no Chinese-token ban (STRATA_Q4_BAN_TOKENS unset)
    .\start_strata_qwen4.ps1 -ThinkTemp 0.9 -AnswerTemp 0.6  # thinking/answer temperature split (-ThinkTemp 0 = off)
    .\start_strata_qwen4.ps1 -Loop -LoopPasses 2   # loop mode (Qwen4-35B-A3B-Loop.safetensors), no MTP/spec, STRATA_Q4_GRAPH=0
    .\start_strata_qwen4.ps1 -DisplayOffMin 3      # old behaviour: let the display turn off after 3 min (Ally X then drops to a ~15W TDP cap)
  While serving (default -DisplayOffMin 0): system never sleeps and the display stays on
  (SetThreadExecutionState ES_CONTINUOUS|ES_SYSTEM_REQUIRED|ES_DISPLAY_REQUIRED, standby-timeout-ac 0, monitor-timeout-ac 0),
  because on Ally X Windows caps the APU at ~15W once the display turns off. Brightness is dimmed to 5% (WMI; ignored if unsupported)
  as a burn-in guard and restored on exit.
  MTP head: Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata (Qwen4 commit e45bb95 / Strata 0.2.29), falls back to Qwen4-35B-A3B-MTP.strata.
  The previous power plan and execution state are restored when the server stops (Ctrl+C).
#>
[CmdletBinding()]
param(
  [ValidateSet('Server16G','Hybrid14G','Compact12G','Fast64K')]
  [string]$Preset = 'Server16G',
  [switch]$QuietGPU,
  [switch]$Force,
  [switch]$NoNgram,
  [switch]$AllowChinese,        # do not ban the Chinese-only tokens (ban_tokens_zh.txt)
  [int]$Port = 8080,
  [string]$BindHost = '127.0.0.1',       # listen address (server.py --host): Tailscale IP = tailnet only; 127.0.0.1 = this PC only; 0.0.0.0 = all NICs
  [int]$Ctx = 0,                # 0 = use preset default (262144 / 131072 / 65536 / 65536)
  [ValidateSet('','fp16','int8','q4')]
  [string]$Kv = '',             # empty = use preset default (int8 / int8 / int8 / fp16)
  [int]$VramReserve = 0,        # 0 = use preset default (1600 / 1600 / 1024 / 2048 MiB)
  [int]$Spec = 2,
  [switch]$Loop,                # loop mode: --loop N --loop-file <Loop.safetensors> --loop-coda auto (no MTP/spec, HIP graphs off)
  [int]$LoopPasses = 2,         # -Loop: number of loop passes
  [int]$GpuBusyPct = 10,        # -QuietGPU: a process using more than this % of a GPU engine counts as heavy
  [int]$GpuMemMiB = 768,        # ... or holding more than this much GPU memory (dedicated + shared)
  [double]$ThinkTemp = 0.9,     # temperature inside <think>...</think> (STRATA_Q4_THINK_TEMP); 0 = disable the split
  [double]$AnswerTemp = 0.6,    # temperature after </think> (STRATA_Q4_ANSWER_TEMP); 0 = use the request temperature
  [int]$DisplayOffMin = 0       # 0 = keep the display on (ES_DISPLAY_REQUIRED, avoids the display-off ~15W cap) + dim to 5%; N > 0 = AC display-off after N min
)
$ErrorActionPreference = 'Stop'

# Resolve preset defaults (explicit CLI parameters override preset values)
$presetMap = @{
  Server16G = @{ Ctx = 262144; Kv = 'int8'; VramReserve = 1600; NoPack = '1' }
  Hybrid14G = @{ Ctx = 131072; Kv = 'int8'; VramReserve = 1600; NoPack = '1' }
  Compact12G = @{ Ctx = 65536; Kv = 'int8'; VramReserve = 1024; NoPack = '1' }
  Fast64K   = @{ Ctx = 65536;  Kv = 'fp16'; VramReserve = 2048; NoPack = '0' }
}
$p = $presetMap[$Preset]
if ($Ctx -le 0)         { $Ctx = $p.Ctx }
if ([string]::IsNullOrEmpty($Kv)) { $Kv = $p.Kv }
if ($VramReserve -le 0) { $VramReserve = $p.VramReserve }
$NoPack = $p.NoPack

$Strata = 'C:\src\Strata'
$Dist   = "$Strata\dist\strata-windows-x64-hip"
$Exe    = "$Dist\strata-q4-lite.exe"
$Models = 'C:\llm\models\Qwen4-35B-A3B-Strata'
$Model  = "$Models\Qwen4-35B-A3B-Compact.strata"
$Mtp    = "$Models\Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"   # updated MTP head (Qwen4 commit e45bb95 / Strata 0.2.29)
if (-not (Test-Path $Mtp)) { $Mtp = "$Models\Qwen4-35B-A3B-MTP.strata" }  # fallback: original MTP head
$Ple    = 'C:\llm\models\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-engram-Q8_0.gguf_file'
$Tok    = "$Models\converted\tokenizer"
if (-not (Test-Path $Ple)) { $Ple = "$Models\Qwen4-35B-A3B-PLE-Q8_0.gguf" }  # fallback: PLE table as downloaded from Hugging Face
if (-not (Test-Path $Tok)) { $Tok = "$Models\tokenizer" }                    # fallback: tokenizer\ folder as downloaded from Hugging Face
$Py     = "$Strata\terminal\.venv\Scripts\python.exe"
$Server = "$Strata\terminal\serve\server.py"
$Cfg    = 'C:\llm\strata_qwen4_cfg.json'
$BanZh  = "$Models\ban_tokens_zh.txt"
if (-not (Test-Path $BanZh)) { $BanZh = "$PSScriptRoot\ban_tokens_zh.txt" }  # fallback: copy shipped next to this script
$LoopFile = "$Models\Qwen4-35B-A3B-Loop.safetensors"

foreach ($f in @($Exe, $Model, $Mtp, $Ple, $Py, $Server)) {
  if (-not (Test-Path $f)) { Write-Host "missing: $f" -ForegroundColor Red; exit 1 }
}
if ($Loop -and -not (Test-Path $LoopFile)) { Write-Host "missing loop file: $LoopFile (-Loop needs it)" -ForegroundColor Red; exit 1 }

# ---------------------------------------------------------------- #1 GPU contention guard
# processes that must never be closed
$Protected = @('System','Idle','dwm','csrss','winlogon','wininit','services','lsass','smss','explorer','svchost','fontdrvhost','sihost',
               'ShellExperienceHost','StartMenuExperienceHost','SearchHost','TextInputHost','ctfmon','audiodg','RuntimeBroker',
               'ApplicationFrameHost','SystemSettings','LockApp','MsMpEng','powershell','pwsh','WindowsTerminal','OpenConsole','conhost',
               'ArmouryCrate','ArmouryCrateSE','ArmourySocketServer','AsusOptimization','GameBar','XboxPcAppFT','amdow','RadeonSoftware','AMDRSServ','atieclxx','atiesrxx')
# GPU-heavy by name even when idle (they keep the iGPU's memory, which is system RAM here)
$KnownHeavy = @('llama-server','llama-cli','ollama','ollama_llama_server','LM Studio','lms','koboldcpp','strata','strata-q4-lite','obs64',
                'Blender','blender','Resolve','HandBrake','vlc','mpc-hc64','PotPlayerMini64','steamwebhelper')

function Get-GpuHeavyProcesses {
  $byPid = @{}
  try {
    $u = (Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 2 -ErrorAction Stop).CounterSamples
    foreach ($s in $u) {
      if ($s.InstanceName -match 'pid_(\d+)_') {
        $p = [int]$Matches[1]
        if (-not $byPid.ContainsKey($p)) { $byPid[$p] = @{ Util = 0.0; Mem = 0.0 } }
        $byPid[$p].Util = [math]::Max($byPid[$p].Util, $s.CookedValue)
      }
    }
  } catch { Write-Host "  (GPU utilisation counters unavailable: $($_.Exception.Message))" -ForegroundColor DarkYellow }
  try {
    $m = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples
    foreach ($s in $m) {
      if ($s.InstanceName -match 'pid_(\d+)_') {
        $p = [int]$Matches[1]
        if (-not $byPid.ContainsKey($p)) { $byPid[$p] = @{ Util = 0.0; Mem = 0.0 } }
        $byPid[$p].Mem += $s.CookedValue / 1MB
      }
    }
  } catch { }
  $out = @()
  foreach ($p in $byPid.Keys) {
    if ($p -eq $PID -or $p -le 4) { continue }
    $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
    if (-not $proc) { continue }
    if ($Protected -contains $proc.ProcessName) { continue }
    $v = $byPid[$p]
    $heavy = ($v.Util -ge $GpuBusyPct) -or ($v.Mem -ge $GpuMemMiB) -or ($KnownHeavy -contains $proc.ProcessName)
    if ($heavy) {
      $out += [pscustomobject]@{ PID = $p; Name = $proc.ProcessName; 'GPU%' = [math]::Round($v.Util, 1); 'GPUMemMiB' = [math]::Round($v.Mem); Title = $proc.MainWindowTitle }
    }
  }
  # known heavy apps that hold no GPU counter instance right now
  foreach ($n in $KnownHeavy) {
    foreach ($proc in (Get-Process -Name $n -ErrorAction SilentlyContinue)) {
      if (-not ($out | Where-Object PID -eq $proc.Id)) {
        $out += [pscustomobject]@{ PID = $proc.Id; Name = $proc.ProcessName; 'GPU%' = 0; 'GPUMemMiB' = 0; Title = $proc.MainWindowTitle }
      }
    }
  }
  return $out | Sort-Object -Property 'GPU%','GPUMemMiB' -Descending
}

function Stop-Gracefully($procInfo) {
  $p = Get-Process -Id $procInfo.PID -ErrorAction SilentlyContinue
  if (-not $p) { return }
  try { if ($p.MainWindowHandle -ne 0) { [void]$p.CloseMainWindow() } } catch { }
  if (-not $p.WaitForExit(5000)) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
  Write-Host ("  closed {0} (pid {1})" -f $procInfo.Name, $procInfo.PID) -ForegroundColor DarkGray
}

$prevScheme = $null
function Set-TurboPower {
  $list = powercfg /list
  $cur = powercfg /getactivescheme
  if ($cur -match '([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})') { $script:prevScheme = $Matches[1] }
  # ROG Ally plans first (Armoury Crate creates "Turbo"), then Windows' High / Ultimate performance
  $want = $null
  foreach ($name in @('Turbo','Ultimate Performance','High performance','Performance')) {
    $line = $list | Where-Object { $_ -match "\(\s*$([regex]::Escape($name))\s*\)" } | Select-Object -First 1
    if ($line -and $line -match '([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})') { $want = @($Matches[1], $name); break }
  }
  if (-not $want) { $want = @('8c5e7fda-e8bf-4a96-9a85-cf2e5c3b1e20', 'High performance') }
  if ($script:prevScheme -eq $want[0]) { Write-Host "  power plan: $($want[1]) (already active)" -ForegroundColor Green; $script:prevScheme = $null; return }
  powercfg /setactive $want[0] 2>$null
  if ($LASTEXITCODE -eq 0) { Write-Host "  power plan: $($want[1]) (was $script:prevScheme, restored on exit)" -ForegroundColor Green }
  else { Write-Host "  could not switch the power plan to $($want[1]); set Turbo in Armoury Crate / Command Center" -ForegroundColor Yellow; $script:prevScheme = $null }
}

if ($QuietGPU) {
  Write-Host 'QuietGPU: checking for GPU-heavy apps...' -ForegroundColor Cyan
  $heavy = @(Get-GpuHeavyProcesses)
  if ($heavy.Count -eq 0) {
    Write-Host '  none found' -ForegroundColor Green
  } else {
    Write-Host '  these apps compete with strata for the 890M (and its share of RAM):' -ForegroundColor Yellow
    $heavy | Format-Table -AutoSize | Out-String | Write-Host
    $close = $Force
    if (-not $Force) { $close = (Read-Host '  close them now? [y/N]') -match '^(y|yes)$' }
    if ($close) { foreach ($h in $heavy) { Stop-Gracefully $h } } else { Write-Host '  left running: expect lower tok/s' -ForegroundColor Yellow }
  }
  Set-TurboPower
}

# ---------------------------------------------------------------- bind address
if ($BindHost -notin @('0.0.0.0','::','127.0.0.1','localhost')) {
  $have = @(Get-NetIPAddress -ErrorAction SilentlyContinue | ForEach-Object { $_.IPAddress })
  if ($have -notcontains $BindHost) {
    Write-Host "bind address $BindHost is not on any interface (Tailscale down?); start Tailscale or pass -BindHost 127.0.0.1" -ForegroundColor Red
    exit 1
  }
}

# ---------------------------------------------------------------- port / leftovers
$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) {
  $owner = Get-Process -Id $busy[0].OwningProcess -ErrorAction SilentlyContinue
  Write-Host "port $Port is in use by $($owner.ProcessName) (pid $($busy[0].OwningProcess)); stop it or pass -Port" -ForegroundColor Red
  exit 1
}
if (Get-Process -Name 'strata-q4-lite' -ErrorAction SilentlyContinue) {
  Write-Host 'WARNING: another strata-q4-lite.exe is running (two copies do not fit in the iGPU memory)' -ForegroundColor Yellow
}

# ---------------------------------------------------------------- server config
$engArgs = @('--model', $Model, '--ple-gguf', $Ple, '--max-ctx', "$Ctx", '--kv', $Kv, '--vram-reserve', "$VramReserve", '--mtp', $Mtp, '--spec', "$Spec")
if ($Loop) {
  $engArgs = @('--model', $Model, '--ple-gguf', $Ple, '--max-ctx', "$Ctx", '--kv', $Kv, '--vram-reserve', "$VramReserve", '--loop', "$LoopPasses", '--loop-file', $LoopFile, '--loop-coda', 'auto')
}
$envs = [ordered]@{
  STRATA_Q4_GRAPH       = '1'
  STRATA_Q4_HIPBLAS     = '1'
  STRATA_Q4_MOE_TC_MODE = '4'
  STRATA_Q4_NO_PACK     = $NoPack
  PATH                  = "$Dist\rocm\bin;$env:PATH"
}
if ($Loop) { $envs['STRATA_Q4_GRAPH'] = '0' }
# #3 n-gram lookahead: via env (server.py drops engine flags it does not know, e.g. --ngram-spec; the CLI takes --ngram-spec)
if (-not $NoNgram) { $envs['STRATA_Q4_NGRAM'] = '1'; $envs['STRATA_Q4_NGRAM_HASH'] = '1'; $envs['STRATA_Q4_NGRAM_BUCKET'] = '1'; $envs['STRATA_Q4_NGRAM_ADAPT'] = '0'; $envs['STRATA_Q4_NGRAM_DRAFT'] = '7'; $envs['STRATA_Q4_NGRAM_CHAIN'] = '0' } else { $envs['STRATA_Q4_NGRAM'] = '0' }
# Japanese-safe Chinese-token suppression (on by default; -AllowChinese = off)
$banOn = $false
if (-not $AllowChinese) {
  if (Test-Path $BanZh) { $envs['STRATA_Q4_BAN_TOKENS'] = $BanZh; $banOn = $true }
  else { Write-Host "WARNING: $BanZh not found - Chinese-token ban is OFF" -ForegroundColor Yellow }
}
# dynamic thinking/answer temperature split
if ($ThinkTemp -gt 0) {
  $envs['STRATA_Q4_THINK_TEMP'] = "$ThinkTemp"
  if ($AnswerTemp -gt 0) { $envs['STRATA_Q4_ANSWER_TEMP'] = "$AnswerTemp" }
}
$cfgObj = [ordered]@{
  exe = $Exe; args = $engArgs; cwd = $Dist; tokenizer = $Tok; model_name = 'Qwen4-35B-A3B-Compact'; env = $envs
}
$cfgObj | ConvertTo-Json -Depth 4 | Set-Content -Path $Cfg -Encoding UTF8

$mode = if ($NoNgram) { 'MTP K=' + $Spec } else { 'MTP K=' + $Spec + ' + n-gram lookahead' }
if ($Loop) { $mode = "loop ${LoopPasses}p" + $(if ($NoNgram) { '' } else { ' + n-gram lookahead' }) }
if ($banOn) { $mode += ', zh-ban on' } else { $mode += ', zh-ban off' }
if ($ThinkTemp -gt 0) { $mode += ", think-temp ${ThinkTemp}/${AnswerTemp}" }
$packLabel = if ($NoPack -eq '1') { 'no-pack' } else { 'packed-s8' }
$graphLabel = if ($Loop) { 'no HIP graphs' } else { 'HIP graphs' }
Write-Host "Starting Qwen4-35B-A3B Compact [Preset: $Preset] ($graphLabel, $mode, ctx $Ctx, kv $Kv, $packLabel, reserve ${VramReserve}MiB)..." -ForegroundColor Cyan
$shownHost = if ($BindHost -in @('0.0.0.0','::')) { '127.0.0.1' } else { $BindHost }
Write-Host "API / Web UI: http://${shownHost}:$Port  (bind $BindHost, config $Cfg)" -ForegroundColor Green
Set-Location "$Strata\terminal\serve"

# ---------------------------------------------------------------- keep awake, keep the display on (avoid the ~15W cap)
# On Ally X, Windows drops the APU to a ~15W power cap once the display turns off, so decode slows down a lot.
# Default (-DisplayOffMin 0): ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED (0x80000003) + monitor-timeout-ac 0,
# and the panel is dimmed to 5% as a burn-in guard. -DisplayOffMin N > 0 restores the old 0x80000001 behaviour.
# Applied after Set-TurboPower so powercfg /change hits the scheme that is active while serving.
if (-not ('StrataPower.Native' -as [type])) {
  Add-Type -Namespace StrataPower -Name Native -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
}
$keepDisplay = ($DisplayOffMin -le 0)
$esFlags = if ($keepDisplay) { [uint32]2147483651 } else { [uint32]2147483649 }  # 0x80000003 / 0x80000001
$esPrev = [StrataPower.Native]::SetThreadExecutionState($esFlags)
if ($esPrev -eq 0) { Write-Host '  SetThreadExecutionState failed (system may sleep)' -ForegroundColor Yellow }
elseif ($keepDisplay) { Write-Host '  keep-awake: ES_CONTINUOUS|ES_SYSTEM_REQUIRED|ES_DISPLAY_REQUIRED (display stays on, no 15W cap)' -ForegroundColor DarkGray }
else { Write-Host '  keep-awake: ES_CONTINUOUS|ES_SYSTEM_REQUIRED (display can turn off; Ally X may drop to ~15W)' -ForegroundColor DarkGray }
powercfg /change standby-timeout-ac 0 2>$null
powercfg /change monitor-timeout-ac $DisplayOffMin 2>$null
if ($keepDisplay) { Write-Host '  AC: display never off, sleep never' -ForegroundColor DarkGray }
else { Write-Host "  AC: display off after $DisplayOffMin min, sleep never" -ForegroundColor DarkGray }

# gentle burn-in guard while the display stays on: dim to 5% (silently skipped when WMI brightness is unsupported)
$prevBrightness = $null
if ($keepDisplay) {
  try {
    $cur = Get-CimInstance -Namespace root/wmi -ClassName WmiMonitorBrightness -ErrorAction Stop | Select-Object -First 1
    if ($cur) { $prevBrightness = [int]$cur.CurrentBrightness }
    Get-CimInstance -Namespace root/wmi -ClassName WmiMonitorBrightnessMethods -ErrorAction Stop |
      ForEach-Object { [void](Invoke-CimMethod -InputObject $_ -MethodName WmiSetBrightness -Arguments @{ Timeout = [uint32]0; Brightness = [byte]5 } -ErrorAction Stop) }
    Write-Host "  brightness: 5% (was $prevBrightness%, restored on exit)" -ForegroundColor DarkGray
  } catch { $prevBrightness = $null }
}

try {
  & $Py $Server --engine strata --config $Cfg --host $BindHost --port $Port
} finally {
  [void][StrataPower.Native]::SetThreadExecutionState([uint32]2147483648)  # 0x80000000 = ES_CONTINUOUS only (clear)
  if ($null -ne $prevBrightness) {
    try {
      Get-CimInstance -Namespace root/wmi -ClassName WmiMonitorBrightnessMethods -ErrorAction Stop |
        ForEach-Object { [void](Invoke-CimMethod -InputObject $_ -MethodName WmiSetBrightness -Arguments @{ Timeout = [uint32]0; Brightness = [byte]$prevBrightness } -ErrorAction Stop) }
    } catch { }
  }
  if ($prevScheme) { powercfg /setactive $prevScheme 2>$null; Write-Host "power plan restored ($prevScheme)" -ForegroundColor DarkGray }
}
