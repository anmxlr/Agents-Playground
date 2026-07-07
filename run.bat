@echo off
echo ===================================================
echo   Starting Agent Academy Sandbox Setup
echo ===================================================

:: Check for python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH. Please install Python.
    pause
    exit /b 1
)

:: Create virtual env if not exists
if not exist .venv (
    echo Creating virtual environment in .venv...
    python -m venv .venv
)

:: Activate virtual env
echo Activating virtual environment...
call .venv\Scripts\activate.bat

:: Upgrade pip and install requirements
echo Installing/Updating dependencies from requirements.txt...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

:: Start backend uvicorn server
echo Starting FastAPI backend on http://localhost:8000 ...
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

pause
