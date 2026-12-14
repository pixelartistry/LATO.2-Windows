@echo off
rem LATO.2 on Windows. See README_WINDOWS.md.
rem   install_windows.bat          prebuilt CUDA extension wheels (no compiler needed)
rem   install_windows.bat build    compile the CUDA extensions (VS 2022 Build Tools + CUDA Toolkit 12.8)
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

where uv >nul 2>nul
if errorlevel 1 goto :no_uv
where git >nul 2>nul
if errorlevel 1 goto :no_git

if exist ".venv\Scripts\python.exe" goto :have_venv
uv venv --python 3.10 --seed .venv
if errorlevel 1 exit /b 1
:have_venv

if /i not "%~1"=="build" goto :run
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :no_vs
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto :no_vs
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 goto :no_vs

:run
".venv\Scripts\python.exe" windows\install.py %*
exit /b %errorlevel%

:no_uv
echo uv was not found. Install it first, then run this file again:
echo     winget install --id=astral-sh.uv -e
exit /b 1
:no_git
echo git was not found. Install Git for Windows first: https://git-scm.com/download/win
exit /b 1
:no_vs
echo Visual Studio 2022 Build Tools with the C++ workload were not found.
echo They are only needed for "install_windows.bat build".
exit /b 1
