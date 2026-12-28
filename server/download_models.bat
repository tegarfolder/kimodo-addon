@echo off
rem Downloads Kimodo's models once, as plain folders in server\models. Safe to run again:
rem finished models are skipped and interrupted downloads resume.
setlocal
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Kimodo is not installed here yet. Run setup_windows.bat first.
  pause
  exit /b 1
)
"%PY%" -W ignore "%~dp0model_files.py" %*
pause
