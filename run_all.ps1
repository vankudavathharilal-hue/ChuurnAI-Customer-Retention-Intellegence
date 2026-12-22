$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$base = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
if (!(Test-Path .venv\Scripts\python.exe)) {
    & $base -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
}
$p = '.\.venv\Scripts\python.exe'
& $p -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $p -m src.eda
if ($LASTEXITCODE -ne 0) { throw 'EDA failed' }
& $p -m src.train --mlflow
if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
& $p -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
& $p -m streamlit run app.py
