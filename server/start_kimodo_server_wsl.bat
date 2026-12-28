@echo off
rem Starts the real Kimodo server inside WSL (default distro: Ubuntu).
rem Extra arguments are passed to kimodo_server.py.
rem Set KIMODO_WSL_DISTRO to use another distro. Models are read from server\models.
setlocal
if not defined KIMODO_WSL_DISTRO set "KIMODO_WSL_DISTRO=Ubuntu"
wsl -d %KIMODO_WSL_DISTRO% --cd "%~dp0." -- bash ./run_server.sh %*
pause
