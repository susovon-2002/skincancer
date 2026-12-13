$ErrorActionPreference = 'Stop'
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Write-Host 'Environment ready. Activate with .\.venv\Scripts\Activate.ps1'
