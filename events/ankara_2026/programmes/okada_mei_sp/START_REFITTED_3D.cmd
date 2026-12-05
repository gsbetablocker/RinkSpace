@echo off
setlocal
call "%~dp0START_LATEST_3D.cmd" %*
exit /b %errorlevel%
