@echo off
rem LATO.2 mesh-to-mesh retopology on Windows.
rem   retopo.bat <mesh file or folder> [vertex count, default 2000] [output folder, default outputs\retopo]
setlocal
set PYTHONUTF8=1
"%~dp0.venv\Scripts\python.exe" "%~dp0windows\retopo.py" %*
exit /b %errorlevel%
