param([switch]$Elevated)
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$InstallDir = Join-Path $env:ProgramFiles 'MH-Speech to Text'
$DistDir = Join-Path $Root 'build\dist\MH-Speech to Text'
$VenvPython = Join-Path $Root '.venv\Scripts\python.exe'

if (-not (Test-Path $InstallDir)) {
    throw "MH-Speech to Text was not found at: $InstallDir"
}

# Program Files needs administrator rights. Elevate this same script once.
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    $args = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Elevated"
    Start-Process powershell.exe -Verb RunAs -ArgumentList $args
    exit
}

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw 'Python Launcher (py) was not found. Install Python 3.12 x64, then run this script again.'
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'Git for Windows was not found. Install Git, then run this script again.'
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw 'Rust/Cargo was not found. Install Rust stable with rustup, then reopen Developer PowerShell for Visual Studio 2022.'
}

Write-Host 'Checking Python 3.12...' -ForegroundColor Cyan
& py -3.12 --version
if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 x64 is required.' }

if (-not (Test-Path $VenvPython)) {
    Write-Host 'Creating the project build environment...' -ForegroundColor Cyan
    & py -3.12 -m venv (Join-Path $Root '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python virtual environment.' }
}

Write-Host 'Installing the exact build dependencies...' -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }
& $VenvPython -m pip install -r (Join-Path $Root 'requirements.txt') -r (Join-Path $Root 'requirements-dev.txt') -c (Join-Path $Root 'constraints.txt')
if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }

# Reuse the already-installed whisper.cpp DLLs. This avoids rebuilding Vulkan.
$InstalledWhisper = Join-Path $InstallDir '_internal\whispercpp'
$BuildWhisper = Join-Path $Root 'build_cache\whispercpp\bin'
if (-not (Test-Path (Join-Path $BuildWhisper 'whisper.dll'))) {
    if (-not (Test-Path (Join-Path $InstalledWhisper 'whisper.dll'))) {
        throw "The installed whisper.cpp files were not found in $InstalledWhisper"
    }
    New-Item -ItemType Directory -Force -Path $BuildWhisper | Out-Null
    Copy-Item (Join-Path $InstalledWhisper '*') $BuildWhisper -Recurse -Force
}

# The notice generator needs the upstream whisper.cpp license even when reusing its DLLs.
$WhisperSource = Join-Path $Root 'build_cache\whisper.cpp'
if (-not (Test-Path (Join-Path $WhisperSource 'LICENSE'))) {
    if (Test-Path $WhisperSource) { Remove-Item $WhisperSource -Recurse -Force }
    & git clone --depth 1 --branch v1.9.4 --filter=blob:none --sparse https://github.com/ggml-org/whisper.cpp $WhisperSource
    if ($LASTEXITCODE -ne 0) { throw 'Could not fetch the whisper.cpp license source.' }
    & git -C $WhisperSource sparse-checkout set LICENSE
    if ($LASTEXITCODE -ne 0) { throw 'Could not fetch the whisper.cpp license file.' }
}

Write-Host 'Building TinyASR native runtime...' -ForegroundColor Cyan
& $VenvPython (Join-Path $Root 'tools\build_tinyasr.py')
if ($LASTEXITCODE -ne 0) { throw 'TinyASR DLL build failed. The installed app has not been changed.' }

Write-Host 'Building the updated MH application...' -ForegroundColor Cyan
& $VenvPython (Join-Path $Root 'tools\make_assets.py')
if ($LASTEXITCODE -ne 0) { throw 'Asset generation failed. The installed app has not been changed.' }
& $VenvPython -m PyInstaller (Join-Path $Root 'installer\mhstt.spec') --noconfirm --distpath (Join-Path $Root 'build\dist') --workpath (Join-Path $Root 'build\work') --log-level WARN
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed. The installed app has not been changed.' }
& $VenvPython (Join-Path $Root 'tools\make_notice.py')
if ($LASTEXITCODE -ne 0) { throw 'License notice generation failed. The installed app has not been changed.' }
if (-not (Test-Path (Join-Path $DistDir 'MH-Speech to Text.exe'))) { throw 'The updated executable was not produced.' }

# Only now touch the installed program. Keep a complete rollback copy first.
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$BackupDir = "$InstallDir.backup-$stamp"
Write-Host "Creating rollback backup: $BackupDir" -ForegroundColor Yellow
Copy-Item $InstallDir $BackupDir -Recurse -Force

Get-Process -Name 'MH-Speech to Text' -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2
$InstalledInternal = Join-Path $InstallDir '_internal'
if (Test-Path $InstalledInternal) { Remove-Item $InstalledInternal -Recurse -Force }
Copy-Item (Join-Path $DistDir '*') $InstallDir -Recurse -Force
Copy-Item (Join-Path $Root 'LICENSE') (Join-Path $InstallDir 'LICENSE.txt') -Force

Write-Host ''
Write-Host 'Update complete. The same MH-Speech to Text installation has been updated.' -ForegroundColor Green
Write-Host "Backup for rollback: $BackupDir" -ForegroundColor Green
Write-Host 'Open MH-Speech to Text, go to Settings > Speech Model, and download TinyASR Persian.' -ForegroundColor Cyan
