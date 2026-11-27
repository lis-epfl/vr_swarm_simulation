<#
Runs DisplayResolutionProbe headless on a bench copy, then (with -Analyse) display_resolution.py on what it saved.

  # the eye as estimated, both displays:
  .\display_resolution_run.ps1 -Mode screens -Tag screens -Sync -Analyse
  .\display_resolution_run.ps1 -Mode sphere -Tag sphere -Analyse
  # the eye a headset run recorded (eyeFovTanLeft, eyeTextureWidth/Height in its _session.json):
  .\display_resolution_run.ps1 -Mode screens -Tag screens_real -Session <run>_session.json -Analyse
  # Custom stream widths on the sphere (a 4096 cube), without the named presets:
  .\display_resolution_run.ps1 -Mode sphere -Tag widths -Streams 3200,4400 -Presets none -Analyse
  # do the feed screens come up at the scale the scene asks for?
  .\display_resolution_run.ps1 -Mode scalecheck -Tag scalecheck

Outputs go to <BenchRoot>\displayres\out_<Tag> (PNGs, poses.json) and, with -Analyse, result_<Tag>.json beside it.
-Sync mirrors this working tree into the copy first (run_bench.ps1 -SyncOnly); without it the copy runs as last synced.
#>
param(
    [Parameter(Mandatory = $true)][ValidateSet('screens', 'sphere', 'scalecheck')][string]$Mode,
    [string]$Tag = $Mode,
    [string]$Scene = 'Assets/Scenes/ScenicPatchCityWorld.unity',
    [int]$Poses = 8,
    [string]$EyeScales = '1,1.3',
    [string]$ScreenScales = '1,1.15,1.3',
    [string]$Streams = '',
    [string]$Presets = '',
    [string]$Session = '',
    [string]$BenchRoot = 'D:\claude_scenic_bench',
    [int]$TimeoutMin = 60,
    [switch]$Sync,
    [switch]$Analyse,
    [string]$Python = "$env:LOCALAPPDATA\miniconda3\envs\stitching\python.exe"
)
$ErrorActionPreference = 'Stop'
$live = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$proj = Join-Path $BenchRoot 'vr_swarm_simulation'
if ($Sync) { & (Join-Path $live 'Assets\Scripts\swarm\Bench\run_bench.ps1') -SyncOnly -BenchRoot $BenchRoot }
if (-not (Test-Path $proj)) { throw "no bench copy at $proj (pass -Sync, and -BenchRoot if it lives elsewhere)" }
$holders = Get-CimInstance Win32_Process -Filter "Name='Unity.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine -match [regex]::Escape($proj) }
if ($holders) { throw "a Unity (pid $(($holders | ForEach-Object ProcessId) -join ', ')) already has $proj open" }

$eye = ''
if ($Session) {
    $s = Get-Content $Session -Raw | ConvertFrom-Json
    if (-not $s.eyeFovTanLeft -or $s.eyeFovTanLeft.Count -ne 4 -or -not $s.eyeTextureWidth) {
        throw "$Session has no eyeFovTanLeft / eyeTextureWidth (a run before 2026-11-26, or the headset was not active)"
    }
    $t = $s.eyeFovTanLeft
    $eye = (@($s.eyeTextureWidth, $s.eyeTextureHeight) + @($t) | ForEach-Object { ([double]$_).ToString([Globalization.CultureInfo]::InvariantCulture) }) -join ','
    "eye from $Session : $eye (scale $($s.eyeTextureScale), $([math]::Round($s.eyeCentrePxPerDeg[0], 2)) px/deg ahead)"
}

$dir = Join-Path $BenchRoot 'displayres'
$out = Join-Path $dir "out_$Tag"
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force $out | Out-Null
Remove-Item (Join-Path $proj 'Library\ilpp.pid') -ErrorAction SilentlyContinue
$env:DISPLAY_RES_OUT = $out
$env:DISPLAY_RES_MODE = $Mode
$env:DISPLAY_RES_SCENE = $Scene
$env:DISPLAY_RES_POSES = "$Poses"
$env:DISPLAY_RES_EYESCALES = $EyeScales
$env:DISPLAY_RES_SCREENSCALES = $ScreenScales
$env:DISPLAY_RES_STREAMS = $Streams
$env:DISPLAY_RES_PRESETS = $Presets
$env:DISPLAY_RES_EYE = $eye
$env:CITY_LAYOUT = ''
$env:STITCH_SHM_SUFFIX = '_displayres'                      # never the live editor's named sections
$env:EXPERIMENT_RECORDER_DIR = Join-Path $dir "recorder_$Tag"   # never the experiment folder

$ver = (Select-String -Path (Join-Path $live 'ProjectSettings\ProjectVersion.txt') -Pattern 'm_EditorVersion:\s*(\S+)').Matches[0].Groups[1].Value
$unityExe = "C:\Program Files\Unity\Hub\Editor\$ver\Editor\Unity.exe"
$ulog = Join-Path $dir "$Tag.unity.log"
$a = @('-batchmode', '-projectPath', "`"$proj`"", '-executeMethod', 'DisplayResolutionProbeLauncher.Run', '-logFile', "`"$ulog`"")
$u = Start-Process -FilePath $unityExe -ArgumentList $a -PassThru -WindowStyle Hidden
$null = $u.Handle
"[$Tag] Unity pid $($u.Id), log $ulog"
if (-not $u.WaitForExit($TimeoutMin * 60000)) { try { $u.Kill() } catch {}; throw "[$Tag] timed out after $TimeoutMin min" }
if (Test-Path (Join-Path $out 'error.txt')) { throw "[$Tag] probe failed: $(Get-Content (Join-Path $out 'error.txt'))" }
if ($Mode -eq 'scalecheck') { Get-Content (Join-Path $out 'scalecheck.csv'); return }
if (-not (Test-Path (Join-Path $out 'poses.json'))) { throw "[$Tag] no poses.json (exit $($u.ExitCode)); see $ulog" }
"[$Tag] done: $out"
if ($Analyse) {
    & $Python (Join-Path $PSScriptRoot 'display_resolution.py') $out --json (Join-Path $dir "result_$Tag.json") | Where-Object { $_ -notmatch ' done$' }
}
