@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\..\..\launchers\START_3D_RESULTS.ps1" -Index "%~dp0..\..\body_fit_continuation.json" -Programme "kanazawa_sumika_sp" -Fresh %*
exit /b %errorlevel%
