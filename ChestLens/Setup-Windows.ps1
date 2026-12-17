param([switch]$Training)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# Use Python 3.12 to match the tested PyTorch and PyArrow wheels.
if (!(Test-Path .venv\Scripts\python.exe)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit Python 3.12 from python.org, then rerun.' }
}
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip setup failed.' }
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
$req = if ($Training) {'requirements-training.txt'} else {'requirements.txt'}
& $python -m pip install -r $req
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
if (!(Test-Path frontend\dist\index.html)) {
    Push-Location frontend
    try {
        npm.cmd ci
        if ($LASTEXITCODE -ne 0) { throw 'npm ci failed. Install Node 22.12+.' }
        npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    } finally { Pop-Location }
}
Write-Host 'Start the FastAPI dashboard with .\.venv\Scripts\python.exe -m uvicorn backend.app:app --port 7860'
