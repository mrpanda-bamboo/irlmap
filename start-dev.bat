@echo off
rem irlmap - development start: installs missing packages, then opens the launcher window.
cd /d "%~dp0"
set PY=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe
if not exist "%PY%" set PY=py
"%PY%" -m pip install -q -r requirements.txt
"%PY%" -m irlmap %*
if errorlevel 1 pause
