@echo off
REM Start the chat app and open it in your browser. Close this window to stop it.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
if not exist .venv\Scripts\python.exe ( echo Run run_windows.bat first to install everything. & pause & exit /b 1 )
echo Loading models (about a minute), then your browser opens http://localhost:8000
start "" cmd /c "timeout /t 60 >nul & start http://localhost:8000"
.venv\Scripts\python -m uvicorn app.api:app --port 8000
pause
