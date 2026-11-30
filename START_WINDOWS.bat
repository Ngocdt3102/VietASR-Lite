@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.11 -m venv .venv || python -m venv .venv || goto error
)
.venv\Scripts\python.exe -c "import torch,numpy,scipy,soundfile" >nul 2>&1
if errorlevel 1 (
  .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto error
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto error
)
.venv\Scripts\python.exe serve.py
if errorlevel 1 goto error
exit /b 0
:error
echo Khong the khoi dong. Kiem tra Python va ket noi mang.
pause
exit /b 1
