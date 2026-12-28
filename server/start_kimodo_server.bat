@echo off
rem Starts the real Kimodo server on Windows, using the environment made by setup_windows.bat.
rem Extra arguments are passed to kimodo_server.py. For WSL use start_kimodo_server_wsl.bat.
rem Models are read from server\models, offline. Get them once with download_models.bat.
rem   TEXT_ENCODER_DEVICE  cpu (default, ~16 GB RAM) or cuda (needs ~17 GB VRAM)
setlocal
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Kimodo is not installed here yet. Run setup_windows.bat first.
  pause
  exit /b 1
)
if not defined TEXT_ENCODER_DEVICE set "TEXT_ENCODER_DEVICE=cpu"
"%PY%" "%~dp0kimodo_server.py" %*
pause
