$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$activeRunner = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains('production_train.py') }
if ($activeRunner) {
    Write-Host 'A production training runner is already active. Resume was not started.'
    exit 2
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project Python environment not found: $python"
}

# Completed production stages are detected and skipped. An unfinished DL
# stage reloads its last completed epoch checkpoint; cached embeddings remain.
& $python (Join-Path $PSScriptRoot 'production_train.py') --memory-limit-gb 14.2
exit $LASTEXITCODE
