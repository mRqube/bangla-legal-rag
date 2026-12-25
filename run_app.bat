@echo off
REM Start the chat app and open it in your browser. Close this window to stop it.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
if not exist .venv\Scripts\python.exe ( echo Run run_windows.bat first to install everything. & pause & exit /b 1 )
echo Checking the index (rebuilt once after an update, 10-30 minutes)...
.venv\Scripts\python -m scripts.build_index --config improved --skip-existing
if errorlevel 1 ( echo Index build failed. & pause & exit /b 1 )
echo Loading models (about a minute), then your browser opens http://localhost:8000
start "" cmd /c "timeout /t 60 >nul & start http://localhost:8000"
REM Fast mode for the demo (the evaluation uses the slower, measured settings):
REM rerank the top 10 sections at 384 tokens, and keep gpt-oss's thinking short.
if not defined RERANK_CANDIDATES set RERANK_CANDIDATES=10
if not defined RERANK_MAX_LENGTH set RERANK_MAX_LENGTH=384
if not defined LLM_REASONING_EFFORT set LLM_REASONING_EFFORT=low
.venv\Scripts\python -m uvicorn app.api:app --port 8000
pause
