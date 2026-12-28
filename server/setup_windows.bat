@echo off
rem Installs NVIDIA Kimodo natively on Windows into server\.venv.
rem Needs: uv, Git, and Visual Studio Build Tools with "Desktop development with C++".
setlocal
set "PY=%~dp0.venv\Scripts\python.exe"
set "KIMODO_COMMIT=e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"

where uv >nul 2>nul || (echo uv not found. Install it with: winget install astral-sh.uv& goto :fail)
where git >nul 2>nul || (echo Git not found. Install it with: winget install Git.Git& goto :fail)

rem Kimodo compiles a C++ module with CMake; use the copy inside Visual Studio if needed.
where cmake >nul 2>nul && goto :have_cmake
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
if exist "%VSWHERE%" for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%I"
if not defined VSDIR (echo Visual Studio Build Tools with C++ not found.& goto :fail)
set "PATH=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%PATH%"
where cmake >nul 2>nul || (echo CMake not found. Add "C++ CMake tools" in the Visual Studio Installer.& goto :fail)
:have_cmake

if not exist "%PY%" (uv venv "%~dp0.venv" --python 3.12 || goto :fail)
echo == Installing PyTorch (CUDA 12.8)
uv pip install --python "%PY%" torch --index-url https://download.pytorch.org/whl/cu128 || goto :fail
echo == Installing Kimodo
uv pip install --python "%PY%" "git+https://github.com/nv-tlabs/kimodo.git@%KIMODO_COMMIT%" "peft<1.0" || goto :fail
"%PY%" -W ignore -c "import torch, motion_correction, kimodo; print('PyTorch', torch.__version__, '- CUDA available:', torch.cuda.is_available())" || goto :fail

echo.
echo Setup done. Three steps left:
echo   1. Request access: https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct
echo   2. Log in once:    "%~dp0.venv\Scripts\hf.exe" auth login
echo   3. Run download_models.bat ^(once, about 17 GB into server\models^)
echo Then run start_kimodo_server.bat
pause
exit /b 0

:fail
echo.
echo Setup stopped. See the message above.
pause
exit /b 1
