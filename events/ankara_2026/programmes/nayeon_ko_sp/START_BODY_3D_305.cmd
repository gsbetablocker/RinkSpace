@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\..\..\launchers\START_3D_RESULTS.ps1" -Registration "%~dp0body_rejected_305.json" -Fresh %*
exit /b %errorlevel%
