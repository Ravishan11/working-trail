@echo off
setlocal EnableExtensions
TITLE Astra_Dec28 - backtest
cd /d "%~dp0"
set "PYEXE="
if exist ".office_python.txt" set /p PYEXE=<".office_python.txt"
if not defined PYEXE if exist "runtime\python.exe" set "PYEXE=%CD%\runtime\python.exe"
if not defined PYEXE if exist "python\python.exe" set "PYEXE=%CD%\python\python.exe"
if not defined PYEXE if exist "python-3.13.15-embed-amd64\python.exe" set "PYEXE=%CD%\python-3.13.15-embed-amd64\python.exe"
if not defined PYEXE (
  for /d %%D in ("%CD%\python-*-embed-amd64") do if exist "%%~fD\python.exe" set "PYEXE=%%~fD\python.exe"
)
if not defined PYEXE (
  echo [ERROR] Portable Python not found. Run installation.bat first.
  pause & exit /b 1
)
"%PYEXE%" backtest.py %*
pause
