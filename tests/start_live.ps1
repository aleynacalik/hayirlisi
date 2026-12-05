<#
Canli test baslaticisi (K4): sunucu (8000) + arayuz (5173) birlikte, tek komutla.

Baslat:   powershell -ExecutionPolicy Bypass -File tests\start_live.ps1
Durdur:   powershell -ExecutionPolicy Bypass -File tests\start_live.ps1 -Stop
Tarayici acmadan: ... -NoBrowser

Gerekenler: .venv (Python 3.12), Node.js. web\node_modules yoksa 'npm install' otomatik calisir.
Mod: assets\flame\flame.npz, contract\mp2flame.npz ve assets\face_landmarker.task uceyi de varsa GERCEK analiz;
     biri eksikse sunucu SAHTE modda (kure) calisir ve hangisinin eksik oldugu yazilir.
Gizlilik: uretilen modeller C:\hack_data\live altina yazilir (repo disi). Yuklenen fotograflar diske yazilmaz.
Not: Dosya ASCII tutuldu (PowerShell 5.1 BOM'suz UTF-8'i bozar).
#>
param([switch]$Stop, [switch]$NoBrowser, [int]$ServerPort = 8000, [int]$WebPort = 5173)

$repo = Split-Path -Parent $PSScriptRoot
$live = "C:\hack_data\live"

function Stop-Live {
    $pids = Get-NetTCPConnection -State Listen -LocalPort $ServerPort, $WebPort -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($p in $pids) { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue; "durduruldu: $p" }
    if (-not $pids) { "calisan bir sey yok (portlar $ServerPort ve $WebPort bos)" }
}

if ($Stop) { Stop-Live; exit 0 }

$py = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { "HATA: .venv yok. Once: py -3.12 -m venv .venv ve requirements kurulumu (README)."; exit 1 }
if (-not (Get-Command node -ErrorAction SilentlyContinue)) { "HATA: Node.js yok (https://nodejs.org)."; exit 1 }
$busy = Get-NetTCPConnection -State Listen -LocalPort $ServerPort, $WebPort -ErrorAction SilentlyContinue
if ($busy) { "HATA: $ServerPort veya $WebPort portu dolu. Once: tests\start_live.ps1 -Stop"; exit 1 }

if (-not (Test-Path (Join-Path $repo "web\node_modules"))) {
    "web\node_modules yok, npm install calisiyor (bir kez, ~20 sn)..."
    Push-Location (Join-Path $repo "web"); npm install --no-audit --no-fund | Out-Null; Pop-Location
}

$need = [ordered]@{
    "assets\flame\flame.npz"        = "flame.npz"
    "contract\mp2flame.npz"         = "mp2flame.npz"
    "assets\face_landmarker.task"   = "face_landmarker.task"
}
$missing = @(); foreach ($k in $need.Keys) { if (-not (Test-Path (Join-Path $repo $k))) { $missing += $need[$k] } }
if ($missing.Count -eq 0) { "MOD: GERCEK analiz (uc varlik da var)." }
else { "MOD: SAHTE (kure). Eksik: " + ($missing -join ", ") + "  -> python tests\setup_flame.py" }

New-Item -ItemType Directory -Force $live | Out-Null
$env:HACK_DATA_DIR = $live
$env:PYTHONIOENCODING = "utf-8"

Start-Process -FilePath $py -WorkingDirectory $repo -WindowStyle Hidden `
    -ArgumentList "-m", "uvicorn", "server.main:app", "--host", "127.0.0.1", "--port", $ServerPort `
    -RedirectStandardOutput (Join-Path $live "server.log") -RedirectStandardError (Join-Path $live "server.err.log") | Out-Null
Start-Process -FilePath "npm.cmd" -WorkingDirectory (Join-Path $repo "web") -WindowStyle Hidden `
    -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", $WebPort `
    -RedirectStandardOutput (Join-Path $live "web.log") -RedirectStandardError (Join-Path $live "web.err.log") | Out-Null

"Baslatiliyor (gercek modda ilk acilis UV sablonunu uretir, 60 sn'ye kadar surebilir)..."
$deadline = (Get-Date).AddSeconds(120)
$ok = $false
while ((Get-Date) -lt $deadline) {
    $s = Get-NetTCPConnection -State Listen -LocalPort $ServerPort -ErrorAction SilentlyContinue
    $w = Get-NetTCPConnection -State Listen -LocalPort $WebPort -ErrorAction SilentlyContinue
    if ($s -and $w) { $ok = $true; break }
    Start-Sleep -Milliseconds 700
}
if (-not $ok) {
    "HATA: 120 sn icinde acilmadi. Gunlukler: $live\server.err.log  ve  $live\web.err.log"
    Get-Content (Join-Path $live "server.err.log") -Tail 8 -ErrorAction SilentlyContinue
    exit 1
}
"HAZIR:  arayuz http://127.0.0.1:$WebPort   sunucu http://127.0.0.1:$ServerPort"
"Gunlukler: $live (server.log, web.log). Durdurmak icin: tests\start_live.ps1 -Stop"
if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$WebPort" }
