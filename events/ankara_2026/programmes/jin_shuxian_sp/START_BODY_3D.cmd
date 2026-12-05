@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\..\..\launchers\START_3D_RESULTS.ps1" -Registration "%~dp0body_motion_pass_1130.json" -Fresh %*
exit /b %errorlevel%
