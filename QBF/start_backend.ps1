# QBF Intelligence Platform - Backend Server Launcher
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Determine project root directory
if (Test-Path "$ScriptDir\backend\venv\Scripts\python.exe") {
    $ProjectDir = $ScriptDir
} elseif (Test-Path "$ScriptDir\qbf-platform\backend\venv\Scripts\python.exe") {
    $ProjectDir = "$ScriptDir\qbf-platform"
} elseif (Test-Path "$ScriptDir\qbf-intelligence-platform\backend\venv\Scripts\python.exe") {
    $ProjectDir = "$ScriptDir\qbf-intelligence-platform"
} else {
    Write-Error "Could not locate backend virtual environment at backend\venv\"
    exit 1
}

Set-Location $ProjectDir
$env:PYTHONIOENCODING = "utf-8"

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  QBF Intelligence Platform - Starting Backend Server" -ForegroundColor Green
Write-Host "  API URL:  http://127.0.0.1:8000" -ForegroundColor Yellow
Write-Host "  API Docs: http://127.0.0.1:8000/docs" -ForegroundColor Yellow
Write-Host "  Health:   http://127.0.0.1:8000/api/health" -ForegroundColor Yellow
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

$VenvPython = Join-Path $ProjectDir "backend\venv\Scripts\python.exe"

& $VenvPython -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
