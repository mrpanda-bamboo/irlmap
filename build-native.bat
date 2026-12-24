@echo off
rem irlmap - builds the Rust kernels (native\) into irlmap\irlmap_native.dll.
rem Needs Rust (rustup, MSVC toolchain). Without the DLL irlmap runs its numpy code instead.
rem Build files go to %TEMP% (OneDrive locks files inside this folder while syncing).
setlocal
cd /d "%~dp0native"
set CARGO_TARGET_DIR=%TEMP%\irlmap-cargo
"%USERPROFILE%\.cargo\bin\cargo.exe" build --release || exit /b 1
copy /y "%CARGO_TARGET_DIR%\release\irlmap_native.dll" "%~dp0irlmap\irlmap_native.dll" >nul
echo irlmap_native.dll built
endlocal
