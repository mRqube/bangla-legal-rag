@echo off
REM One-click setup and full evaluation for Windows.
REM Double-click this file, or run it from a terminal in this folder.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

REM --- 1. API keys -------------------------------------------------------------------
if not exist .env copy .env.example .env >nul
findstr /r /c:"^GROQ_API_KEY=..*" .env >nul
if errorlevel 1 goto :needkeys

REM --- 2. Python environment -------------------------------------------------------
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  python -m venv .venv
  if errorlevel 1 (
    echo Python 3.10 or newer was not found. Install it from python.org and tick "Add to PATH".
    pause & exit /b 1
  )
)
set PY=.venv\Scripts\python.exe
echo Installing packages (first time takes several minutes)...
%PY% -m pip install --quiet --upgrade pip
%PY% -m pip install --quiet -r requirements.txt
if errorlevel 1 ( echo Package install failed. & pause & exit /b 1 )
%PY% -m pytest -q -p no:cacheprovider
if errorlevel 1 ( echo Offline tests failed. & pause & exit /b 1 )

REM --- 2b. Check keys and model names with one tiny call each ----------------
%PY% -m scripts.check_llm
if errorlevel 1 ( echo Fix the problem above, then run this file again. & pause & exit /b 1 )

REM --- 3. Official text of the Act -------------------------------------------------
if not exist data\raw\bangladesh_labour_act_2006.html (
  %PY% -m scripts.fetch_bdlaws
  if errorlevel 1 ( echo Could not download the Act from bdlaws. & pause & exit /b 1 )
)

REM --- 4. Indexes (downloads about 3 GB of models the first time) -----------------
%PY% -m scripts.build_index --config kw_baseline kw_improved baseline improved --skip-existing
if errorlevel 1 ( echo Index build failed. & pause & exit /b 1 )

REM --- 5. Evaluation ---------------------------------------------------------------
%PY% -m evaluation.evaluate --configs kw_baseline kw_improved --retrieval-only --update-readme
%PY% -m evaluation.evaluate --configs baseline improved --update-readme
if errorlevel 2 ( echo. & echo Free daily limit reached. Progress is saved: run this file again later, it continues where it stopped. & pause & exit /b 2 )
if errorlevel 1 ( echo Evaluation stopped with an error. Re-run this file: finished answers are cached. & pause & exit /b 1 )

echo.
echo ============================================================
echo Done. Results are in results\REPORT.md and in README.md.
echo Next: check the judge on 20 answers by running
echo     .venv\Scripts\python -m scripts.hand_grade --config improved
echo Then: git add -A, git commit -m "Add results", git push
echo ============================================================
pause
exit /b 0

:needkeys
echo.
echo Your API keys are missing. Notepad will open .env:
echo   paste your Groq key after   GROQ_API_KEY=
echo   (a Gemini key after GOOGLE_API_KEY= is optional)
echo Save, close Notepad, and run this file again.
start notepad .env
pause
exit /b 1
