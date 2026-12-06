# Creates "Qwen4 Launcher.lnk" on the current user's Desktop for Qwen4_Launcher.ps1 (same folder).
# Usage:  .\scripts\allyx\install_desktop_shortcut.ps1                     # Web UI on this PC only (127.0.0.1)
#         .\scripts\allyx\install_desktop_shortcut.ps1 -BindHost 100.x.y.z # your Tailscale IP (remote access)
param([string]$BindHost = '127.0.0.1')

$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'Qwen4_Launcher.ps1'
if (-not (Test-Path $launcher)) { throw "not found: $launcher" }

$psExe   = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$argLine = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$launcher`""
$argLine += " -BindHost $BindHost"

$lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Qwen4 Launcher.lnk'
$sc = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
$sc.TargetPath       = $psExe
$sc.Arguments        = $argLine
$sc.WorkingDirectory = $PSScriptRoot
$sc.IconLocation     = "$psExe,0"
$sc.Description      = 'Strata Qwen4 GUI launcher (Radeon 890M)'
$sc.Save()
Write-Host "Created: $lnk" -ForegroundColor Green
Write-Host "  -> $psExe $argLine"
