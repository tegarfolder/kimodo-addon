@echo off
rem Starts the GPU-free test server (procedural motion, not AI) on Windows.
rem Uses the Python bundled with Blender (it ships numpy). Set KIMODO_PYTHON to override.
setlocal
set "PY=%KIMODO_PYTHON%"
if not defined PY (
  for /d %%D in ("%ProgramFiles%\Blender Foundation\Blender *") do (
    for /d %%V in ("%%D\*") do (
      if exist "%%V\python\bin\python.exe" set "PY=%%V\python\bin\python.exe"
    )
  )
)
if not defined PY (
  echo Could not find Blender's Python. Set KIMODO_PYTHON to a python.exe that has numpy.
  pause
  exit /b 1
)
echo Using %PY%
"%PY%" "%~dp0kimodo_server.py" --mock %*
pause
