@echo off
rem Start Utatte (creates the environment and builds the UI on first run).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating Python environment...
  py -3.12 -m venv .venv || python -m venv .venv
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu132
  .venv\Scripts\python.exe -m pip install -e .[dev]
)
.venv\Scripts\python.exe -c "import onnxruntime, pypinyin, syllabreak" >nul 2>&1 || .venv\Scripts\python.exe -m pip install -e .[dev]
if not exist web\dist\index.html (
  echo Building the web UI...
  pushd web
  call npm install
  call npm run build
  popd
)
.venv\Scripts\python.exe -m utatte.cli serve --tailnet %*
