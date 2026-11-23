@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\..\..\launchers\START_3D_RESULTS.ps1" -Registration "%~dp0fit_v11\whole_pose_1122.json" -Fresh %*
exit /b %errorlevel%
