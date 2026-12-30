@echo off
setlocal EnableExtensions
TITLE Astra_Dec28 - Portable Setup
cd /d "%~dp0"

set "PY_VER=3.12.10"
set "PY_DIR=%CD%\python"
set "PY_EXE=%PY_DIR%\python.exe"
set "RUNTIME_DIR=%CD%\runtime"
set "PY_ZIP=%RUNTIME_DIR%\python-%PY_VER%-embeddable-amd64.zip"
set "PY_URL=https://www.python.org/ftp/python/%PY_VER%/python-%PY_VER%-embeddable-amd64.zip"
set "GETPIP=%RUNTIME_DIR%\get-pip.py"
set "GETPIP_URL=https://bootstrap.pypa.io/get-pip.py"

echo ============================================================
echo  Astra_Dec28
echo  PORTABLE PYTHON SETUP - PAPER ONLY
echo ============================================================
echo.
echo This build does NOT use Windows Python, PATH, py.exe,
echo or the Microsoft Store Python alias.
echo Portable Python will live only inside:
echo   %PY_DIR%
echo.

if not exist "%RUNTIME_DIR%" mkdir "%RUNTIME_DIR%"

if exist "%PY_EXE%" (
  rem Existing portable runtime: repair project-root import path before continuing.
  if exist "%PY_DIR%\python312._pth" powershell -NoProfile -ExecutionPolicy Bypass -Command "$p='%PY_DIR%\python312._pth'; $lines=@(Get-Content $p); if(-not ($lines -contains '..')) { $out=@(); $inserted=$false; foreach($line in $lines){ if((-not $inserted) -and ($line -eq '.')){ $out += $line; $out += '..'; $inserted=$true } else { $out += $line } }; if(-not $inserted){ $out += '..' }; $out=$out -replace '^#import site$','import site'; Set-Content -Encoding ASCII -Path $p -Value $out }" >nul 2>&1
  goto :python_ready
)

echo [1/5] Portable Python not found. Preparing Python %PY_VER%...

if not exist "%PY_ZIP%" (
  echo       Downloading official Windows embeddable Python...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri '%PY_URL%' -OutFile '%PY_ZIP%'" >nul 2>&1
  if errorlevel 1 (
    if exist "%PY_ZIP%" del /q "%PY_ZIP%" >nul 2>&1
    where curl.exe >nul 2>&1
    if errorlevel 1 goto :python_download_failed
    curl.exe -L --fail --retry 2 --connect-timeout 20 -o "%PY_ZIP%" "%PY_URL%"
    if errorlevel 1 goto :python_download_failed
  )
) else (
  echo       Using cached portable Python package in runtime folder.
)

if exist "%PY_DIR%" rmdir /s /q "%PY_DIR%"
mkdir "%PY_DIR%"

echo [2/5] Extracting portable Python locally...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%PY_ZIP%' -DestinationPath '%PY_DIR%' -Force" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Could not extract portable Python.
  goto :fail
)

if not exist "%PY_EXE%" (
  echo [ERROR] Portable python.exe was not created.
  goto :fail
)

rem Embeddable Python is isolated by default.
rem Add the project root (..) to sys.path and enable site-packages.
if exist "%PY_DIR%\python312._pth" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$p='%PY_DIR%\python312._pth'; $lines=@(Get-Content $p); $out=@(); $inserted=$false; foreach($line in $lines){ if((-not $inserted) -and ($line -eq '.')){ $out += $line; if(-not ($lines -contains '..')){ $out += '..' }; $inserted=$true } else { $out += $line } }; if((-not $inserted) -and (-not ($lines -contains '..'))){ $out += '..' }; $out = $out -replace '^#import site$','import site'; Set-Content -Encoding ASCII -Path $p -Value $out" >nul 2>&1
)
if not exist "%PY_DIR%\Lib" mkdir "%PY_DIR%\Lib"
if not exist "%PY_DIR%\Lib\site-packages" mkdir "%PY_DIR%\Lib\site-packages"

:python_ready
echo [3/5] Portable Python check...
"%PY_EXE%" --version
if errorlevel 1 (
  echo [ERROR] Local portable Python cannot start.
  goto :fail
)

"%PY_EXE%" -m pip --version >nul 2>&1
if errorlevel 1 (
  echo       Bootstrapping pip inside portable Python...
  if not exist "%GETPIP%" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri '%GETPIP_URL%' -OutFile '%GETPIP%'" >nul 2>&1
    if errorlevel 1 (
      if exist "%GETPIP%" del /q "%GETPIP%" >nul 2>&1
      where curl.exe >nul 2>&1
      if errorlevel 1 goto :pip_download_failed
      curl.exe -L --fail --retry 2 --connect-timeout 20 -o "%GETPIP%" "%GETPIP_URL%"
      if errorlevel 1 goto :pip_download_failed
    )
  )
  "%PY_EXE%" "%GETPIP%" --no-warn-script-location
  if errorlevel 1 (
    echo [ERROR] Could not bootstrap pip in portable Python.
    goto :fail
  )
)

echo [4/5] Installing bot packages into portable Python...
"%PY_EXE%" -m pip install --disable-pip-version-check --no-warn-script-location -r requirements.txt
if errorlevel 1 (
  echo [ERROR] Package installation failed.
  echo If the office network blocks PyPI, connect once to an allowed network and rerun installation.bat.
  goto :fail
)

if not exist ".env" copy ".env.example" ".env" >nul
if not exist "data" mkdir "data"
if not exist "data\browser_profile" mkdir "data\browser_profile"

REM --- Office laptop browser mode -----------------------------------------
REM Use the installed Microsoft Edge browser. No Chromium download is needed.
echo.
echo [4b/5] Checking installed Microsoft Edge for the LLM entry gate...
where msedge.exe >nul 2>&1
if errorlevel 1 (
  if exist "%ProgramFiles(x86)%\\Microsoft\\Edge\\Application\\msedge.exe" (
    echo Microsoft Edge found in Program Files.
  ) else if exist "%ProgramFiles%\\Microsoft\\Edge\\Application\\msedge.exe" (
    echo Microsoft Edge found in Program Files.
  ) else (
    echo [WARN] Edge was not found on PATH. Install/enable Microsoft Edge,
    echo        or set BROWSER_CHANNEL=chrome in .env if Chrome is installed.
  )
) else (
  echo Microsoft Edge found.
)
echo Chromium download skipped - this office build uses installed Edge by default.

echo [5/5] Running offline self-tests...
"%PY_EXE%" -m pytest -q tests
if errorlevel 1 (
  echo [ERROR] Tests failed. Do not run this build until fixed.
  goto :fail
)

echo.
echo ============================================================
echo  PORTABLE SETUP COMPLETE
echo ============================================================
echo Python: %PY_EXE%
echo No Windows Python installation was used.
echo No PATH change was made.
echo Double-click start.bat to run the PAPER bot.
echo ============================================================
pause
exit /b 0

:python_download_failed
echo.
echo [ERROR] Could not download the official portable Python package.
echo Office firewall/proxy may be blocking python.org.
echo Required URL:
echo %PY_URL%
echo.
echo You can also copy that ZIP manually into:
echo %RUNTIME_DIR%
echo and rerun installation.bat.
goto :fail

:pip_download_failed
echo.
echo [ERROR] Could not download the local pip bootstrap file.
echo Office firewall/proxy may be blocking bootstrap.pypa.io.
echo Required URL:
echo %GETPIP_URL%
echo.
echo You can copy get-pip.py manually into:
echo %RUNTIME_DIR%
echo and rerun installation.bat.
goto :fail

:fail
echo.
echo Setup stopped. Nothing was installed into Windows.
echo The bot only uses files inside this folder.
pause
exit /b 1
