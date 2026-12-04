@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
if errorlevel 1 (echo Could not create the virtual environment. Install Python 3.12+ from python.org first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup finished. Next: run_tests_windows.bat, then run_app_windows.bat
pause
