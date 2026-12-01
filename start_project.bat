@echo off
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Please install Python and add it to PATH.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
)

echo Installing project dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo Starting TalentMatch AI...
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true

pause
