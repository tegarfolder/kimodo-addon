@echo off
rem Double-click to install Kimodo on this PC. Optional: another folder, for example
rem   "Install Kimodo.bat" -InstallDir "D:\kimodo-addon"
title Kimodo installer
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%
