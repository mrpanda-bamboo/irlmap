@echo off
rem irlmap - builds irlmap.exe (one file, no console) into this folder.
rem It keeps its download cache and settings next to itself (cache\, settings.json).
rem Build files go to %%TEMP%% (OneDrive locks files inside this folder while syncing).
cd /d "%~dp0"
set PY=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe
if not exist "%PY%" set PY=py
"%PY%" -m pip install -q -r requirements.txt pyinstaller
rem Rust kernels (optional: without Rust the existing irlmap\irlmap_native.dll is used)
if exist "%USERPROFILE%\.cargo\bin\cargo.exe" call "%~dp0build-native.bat"
"%PY%" -m PyInstaller --noconfirm --clean --onefile --windowed --name irlmap ^
  --icon "%~dp0irlmap\web\static\icon.ico" ^
  --add-data "%~dp0irlmap\web\static;irlmap\web\static" ^
  --add-data "%~dp0irlmap\acapp;irlmap\acapp" ^
  --add-binary "%~dp0irlmap\irlmap_native.dll;irlmap" ^
  --collect-all webview --collect-all clr_loader --collect-all pythonnet ^
  --distpath "%~dp0." --workpath "%TEMP%\irlmap-pyinstaller" --specpath "%TEMP%\irlmap-pyinstaller" ^
  tools\exe_entry.py
if errorlevel 1 pause
