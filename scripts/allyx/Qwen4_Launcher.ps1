# Qwen4 Launcher - touch-friendly WPF GUI for start_strata_qwen4.ps1 (same folder; ROG Xbox Ally X)
# -ValidateOnly : parse the XAML and bind controls without showing the window (exit 0 = OK)
# -BindHost     : listen address passed to start_strata_qwen4.ps1 (default 127.0.0.1 = this PC only;
#                 your Tailscale IP = tailnet only; 0.0.0.0 = all NICs)
param(
  [switch]$ValidateOnly,
  [string]$BindHost = '127.0.0.1'
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase

$Script:Port      = 8080
$Script:BindHost  = $BindHost
$Script:UrlHost   = if ($BindHost -in @('0.0.0.0','::')) { '127.0.0.1' } else { $BindHost }
$Script:Url       = "http://$($Script:UrlHost):$($Script:Port)"
$Script:StartPs1  = Join-Path $PSScriptRoot 'start_strata_qwen4.ps1'
$Script:LogFile   = Join-Path $env:TEMP 'strata_qwen4_launcher.log'
$Script:Pending   = $null   # preset waiting for port 8080 to free up after a stop
$Script:PendingAt = $null

[xml]$xaml = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="Qwen4 Launcher" Width="560" Height="620" MinWidth="480" MinHeight="520"
        WindowStartupLocation="CenterScreen" Background="#0F172A"
        FontFamily="Yu Gothic UI, Segoe UI" Foreground="#E2E8F0">
  <Window.Resources>
    <Style x:Key="Btn" TargetType="Button">
      <Setter Property="Foreground" Value="#F8FAFC"/>
      <Setter Property="Background" Value="#334155"/>
      <Setter Property="BorderBrush" Value="#475569"/>
      <Setter Property="FontSize" Value="15"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Margin" Value="5"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="Bd" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}"
                    BorderThickness="1" CornerRadius="12" Padding="8,6">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="Opacity" Value="0.88"/></Trigger>
              <Trigger Property="IsPressed" Value="True"><Setter TargetName="Bd" Property="Opacity" Value="0.65"/></Trigger>
              <Trigger Property="IsEnabled" Value="False"><Setter TargetName="Bd" Property="Opacity" Value="0.4"/></Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>
    <Style x:Key="Preset" TargetType="Button" BasedOn="{StaticResource Btn}">
      <Setter Property="Background" Value="#1D4ED8"/>
      <Setter Property="BorderBrush" Value="#3B82F6"/>
      <Setter Property="MinHeight" Value="72"/>
    </Style>
    <Style TargetType="CheckBox">
      <Setter Property="Foreground" Value="#E2E8F0"/>
      <Setter Property="FontSize" Value="12.5"/>
      <Setter Property="Margin" Value="2,3"/>
      <Setter Property="VerticalContentAlignment" Value="Center"/>
      <Setter Property="LayoutTransform"><Setter.Value><ScaleTransform ScaleX="1.25" ScaleY="1.25"/></Setter.Value></Setter>
    </Style>
  </Window.Resources>
  <ScrollViewer VerticalScrollBarVisibility="Auto" PanningMode="VerticalOnly">
    <StackPanel Margin="12">
      <!-- Live status header -->
      <Border Background="#1E293B" CornerRadius="14" Padding="14,10" Margin="0,0,0,8">
        <StackPanel>
          <DockPanel>
            <Border x:Name="Badge" DockPanel.Dock="Left" CornerRadius="10" Padding="12,4" Background="#475569">
              <TextBlock x:Name="BadgeText" Text="確認中..." FontSize="16" FontWeight="Bold" Foreground="White"/>
            </Border>
            <TextBlock x:Name="TempText" DockPanel.Dock="Right" HorizontalAlignment="Right" VerticalAlignment="Center"
                       FontSize="18" FontWeight="SemiBold" Text="THRM -- °C"/>
          </DockPanel>
          <TextBlock x:Name="UrlText" Margin="0,8,0,0" FontSize="14" Foreground="#93C5FD" Text="http://127.0.0.1:8080"/>
          <TextBlock x:Name="PidText" Margin="0,2,0,0" FontSize="13" Foreground="#94A3B8" Text="PID: -"/>
          <TextBlock x:Name="MsgText" Margin="0,2,0,0" FontSize="13" Foreground="#FBBF24" TextWrapping="Wrap" Text=""/>
        </StackPanel>
      </Border>

      <!-- Presets 2x2 -->
      <UniformGrid Rows="2" Columns="2">
        <Button x:Name="BtnServer16G" Style="{StaticResource Preset}" Tag="Server16G">
          <StackPanel><TextBlock Text="Server16G" FontSize="19" FontWeight="Bold" HorizontalAlignment="Center"/>
            <TextBlock Text="16GB/8GB ・ 256K int8 (既定)" FontSize="12.5" Foreground="#BFDBFE" HorizontalAlignment="Center"/></StackPanel>
        </Button>
        <Button x:Name="BtnHybrid14G" Style="{StaticResource Preset}" Tag="Hybrid14G">
          <StackPanel><TextBlock Text="Hybrid14G" FontSize="19" FontWeight="Bold" HorizontalAlignment="Center"/>
            <TextBlock Text="14GB/10GB ・ 128K int8" FontSize="12.5" Foreground="#BFDBFE" HorizontalAlignment="Center"/></StackPanel>
        </Button>
        <Button x:Name="BtnCompact12G" Style="{StaticResource Preset}" Tag="Compact12G">
          <StackPanel><TextBlock Text="Compact12G" FontSize="19" FontWeight="Bold" HorizontalAlignment="Center"/>
            <TextBlock Text="12GB/12GB ・ 64K int8" FontSize="12.5" Foreground="#BFDBFE" HorizontalAlignment="Center"/></StackPanel>
        </Button>
        <Button x:Name="BtnFast64K" Style="{StaticResource Preset}" Tag="Fast64K">
          <StackPanel><TextBlock Text="Fast64K" FontSize="19" FontWeight="Bold" HorizontalAlignment="Center"/>
            <TextBlock Text="16GB/8GB ・ 64K fp16 最速" FontSize="12.5" Foreground="#BFDBFE" HorizontalAlignment="Center"/></StackPanel>
        </Button>
      </UniformGrid>

      <!-- Options -->
      <Border Background="#1E293B" CornerRadius="14" Padding="12,6" Margin="0,8,0,8">
        <StackPanel>
          <CheckBox x:Name="ChkQuiet" IsChecked="True" Content="QuietGPU (-QuietGPU -Force)"/>
          <CheckBox x:Name="ChkTemp"  IsChecked="True" Content="動的温度切替 0.9→0.6 (-ThinkTemp 0.9 -AnswerTemp 0.6)"/>
          <CheckBox x:Name="ChkBan"   IsChecked="True" Content="簡体字BAN ON"/>
          <CheckBox x:Name="ChkDisp"  IsChecked="False" Content="画面オフ 3分 (-DisplayOffMin 3、オフ中は約15W制限)"/>
          <CheckBox x:Name="ChkLoop"  IsChecked="False" Content="Loop モード 2周 (-Loop)"/>
        </StackPanel>
      </Border>

      <!-- Actions -->
      <Button x:Name="BtnStop" Style="{StaticResource Btn}" Background="#DC2626" BorderBrush="#F87171"
              MinHeight="64" FontSize="22" FontWeight="Bold" Content="停止 (STOP)"/>
      <UniformGrid Columns="2">
        <Button x:Name="BtnWeb" Style="{StaticResource Btn}" MinHeight="54" FontSize="16" Content="Web UI を開く"/>
        <Button x:Name="BtnLog" Style="{StaticResource Btn}" MinHeight="54" FontSize="16" Content="ログを開く"/>
      </UniformGrid>
    </StackPanel>
  </ScrollViewer>
</Window>
'@

$reader = New-Object System.Xml.XmlNodeReader $xaml
$win = [Windows.Markup.XamlReader]::Load($reader)
$ui = @{}
foreach ($n in 'Badge','BadgeText','TempText','UrlText','PidText','MsgText','BtnServer16G','BtnHybrid14G','BtnCompact12G',
               'BtnFast64K','ChkQuiet','ChkTemp','ChkBan','ChkDisp','ChkLoop','BtnStop','BtnWeb','BtnLog') {
  $ui[$n] = $win.FindName($n)
  if ($null -eq $ui[$n]) { throw "XAML control not found: $n" }
}
if ($ValidateOnly) { Write-Output "XAML OK ($($ui.Count) controls)"; $win.Close(); exit 0 }

# ------------------------------------------------------------------ helpers
function Get-ServerPythons {
  # only Strata's server.py on our port; never dev_mcp_server.py / job_watcher.py
  @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object {
      $c = [string]$_.CommandLine
      $c -match '\\serve\\server\.py' -and $c -match "--port\s+$($Script:Port)\b" -and
      $c -notmatch 'dev_mcp_server\.py' -and $c -notmatch 'job_watcher\.py'
  })
}

function Get-ServerState {
  $st = [ordered]@{ Running = $false; ListenPid = $null; EnginePid = $null }
  try {
    $l = Get-NetTCPConnection -LocalPort $Script:Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($l) { $st.ListenPid = $l.OwningProcess }
  } catch {}
  $e = Get-Process -Name 'strata-q4-lite' -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($e) { $st.EnginePid = $e.Id }
  $st.Running = [bool]($st.ListenPid -or $st.EnginePid)
  [pscustomobject]$st
}

function Get-ApuTemp {
  try {
    $z = Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation -ErrorAction Stop |
         Where-Object { $_.Name -match 'THRM' } | Select-Object -First 1
    if (-not $z) { return $null }
    if ($z.HighPrecisionTemperature) { return [math]::Round($z.HighPrecisionTemperature / 10.0 - 273.15, 1) }
    return [math]::Round($z.Temperature - 273.15, 1)
  } catch { return $null }
}

function Set-Msg([string]$t) { $ui.MsgText.Text = $t }

function Stop-Server {
  # polite unload first (frees VRAM), then kill the server.py tree (+ engine)
  try {
    Invoke-WebRequest -UseBasicParsing -Method Post -Uri "$($Script:Url)/unload" -Body '{}' -ContentType 'application/json' `
      -Headers @{ Origin = $Script:Url } -TimeoutSec 3 | Out-Null
  } catch {}
  $n = 0
  foreach ($p in (Get-ServerPythons)) {
    & taskkill.exe /PID $p.ProcessId /T /F 2>&1 | Out-Null; $n++
  }
  foreach ($e in @(Get-Process -Name 'strata-q4-lite' -ErrorAction SilentlyContinue)) {
    try { Stop-Process -Id $e.Id -Force -ErrorAction Stop; $n++ } catch {}
  }
  # the wrapper powershell (start_strata_qwen4.ps1) is left to exit on its own so its finally block restores the power plan
  $n
}

function Start-Server([string]$preset) {
  $a = @("-Preset $preset", "-BindHost $($Script:BindHost)")
  if ($ui.ChkQuiet.IsChecked) { $a += '-QuietGPU -Force' }
  if ($ui.ChkTemp.IsChecked)  { $a += '-ThinkTemp 0.9 -AnswerTemp 0.6' } else { $a += '-ThinkTemp 0' }
  if (-not $ui.ChkBan.IsChecked) { $a += '-AllowChinese' }
  if ($ui.ChkDisp.IsChecked)  { $a += '-DisplayOffMin 3' } else { $a += '-DisplayOffMin 0' }
  if ($ui.ChkLoop.IsChecked)  { $a += '-Loop' }
  $argLine = $a -join ' '
  try {
    "===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') launcher: $($Script:StartPs1) $argLine =====" |
      Out-File -FilePath $Script:LogFile -Encoding unicode
  } catch {}
  $cmd = "& '$($Script:StartPs1)' $argLine *>> '$($Script:LogFile)'"
  Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden -WorkingDirectory $PSScriptRoot `
    -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', "`"$cmd`"") | Out-Null
  Set-Msg "起動中: $preset ($argLine)"
}

function Invoke-Preset([string]$preset) {
  $st = Get-ServerState
  if ($st.Running) {
    $r = [System.Windows.MessageBox]::Show($win, "サーバーは稼働中です。停止して $preset で再起動しますか?",
           'Qwen4 Launcher', 'YesNo', 'Question')
    if ($r -ne 'Yes') { return }
    Stop-Server | Out-Null
    $Script:Pending = $preset; $Script:PendingAt = Get-Date
    Set-Msg "停止中… ポート $($Script:Port) の解放を待って $preset を起動します"
    return
  }
  Start-Server $preset
}

function Update-Status {
  try {
    $st = Get-ServerState
    if ($st.Running) {
      $ui.Badge.Background = '#16A34A'; $ui.BadgeText.Text = '稼働中 (RUNNING)'
    } else {
      $ui.Badge.Background = '#475569'; $ui.BadgeText.Text = '停止中 (STOPPED)'
    }
    $ui.UrlText.Text = $Script:Url
    $pidTxt = @()
    if ($st.ListenPid) { $pidTxt += "server $($st.ListenPid)" }
    if ($st.EnginePid) { $pidTxt += "engine $($st.EnginePid)" } elseif ($st.ListenPid) { $pidTxt += 'engine 未ロード' }
    $ui.PidText.Text = 'PID: ' + $(if ($pidTxt) { $pidTxt -join ' / ' } else { '-' })
    $t = Get-ApuTemp
    if ($null -ne $t) {
      $ui.TempText.Text = "THRM $t °C"
      $ui.TempText.Foreground = $(if ($t -ge 85) { '#F87171' } elseif ($t -ge 70) { '#FBBF24' } else { '#E2E8F0' })
    } else { $ui.TempText.Text = 'THRM -- °C' }

    if ($Script:Pending) {
      if (-not $st.ListenPid -and -not $st.EnginePid) {
        $p = $Script:Pending; $Script:Pending = $null; Start-Server $p
      } elseif (((Get-Date) - $Script:PendingAt).TotalSeconds -gt 30) {
        Set-Msg "ポート $($Script:Port) が解放されません ($($Script:Pending) の起動を中止)"; $Script:Pending = $null
      }
    }
  } catch { Set-Msg "状態取得エラー: $($_.Exception.Message)" }
}

# ------------------------------------------------------------------ events
foreach ($b in 'BtnServer16G','BtnHybrid14G','BtnCompact12G','BtnFast64K') {
  $ui[$b].Add_Click({ param($s, $e) Invoke-Preset ([string]$s.Tag) })
}
$ui.BtnStop.Add_Click({
  $Script:Pending = $null
  $n = Stop-Server
  Set-Msg $(if ($n) { "停止しました ($n プロセス)" } else { '停止対象のプロセスはありません' })
  Update-Status
})
$ui.BtnWeb.Add_Click({ Start-Process "$($Script:Url)/" })
$ui.BtnLog.Add_Click({
  if (Test-Path $Script:LogFile) { Start-Process notepad.exe -ArgumentList "`"$($Script:LogFile)`"" }
  else { Set-Msg "ログがありません: $($Script:LogFile)" }
})

$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromSeconds(2)
$timer.Add_Tick({ Update-Status })
$win.Add_Loaded({ Update-Status; $timer.Start() })
$win.Add_Closed({ $timer.Stop() })
[void]$win.ShowDialog()
