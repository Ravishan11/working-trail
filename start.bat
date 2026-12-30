@echo off
setlocal EnableExtensions
TITLE Astra_Dec28 - PAPER
cd /d "%~dp0"

set "PYEXE=%CD%\python\python.exe"
set "PYPTH=%CD%\python\python312._pth"

echo ============================================================
echo  Astra_Dec28 - PAPER ONLY
echo ============================================================

if not exist "%PYEXE%" (
  echo [ERROR] Portable Python is not installed in this folder.
  echo Run installation.bat once first.
  echo.
  echo This office build intentionally does NOT use system Python,
  echo Windows PATH, py.exe, or the Microsoft Store alias.
  pause
  exit /b 1
)

rem Repair embeddable-Python import isolation if required.
rem The project lives one folder above python\, so '..' must be on sys.path.
if exist "%PYPTH%" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$p='%PYPTH%'; $lines=@(Get-Content $p); if(-not ($lines -contains '..')) { $out=@(); $inserted=$false; foreach($line in $lines){ if((-not $inserted) -and ($line -eq '.')){ $out += $line; $out += '..'; $inserted=$true } else { $out += $line } }; if(-not $inserted){ $out += '..' }; $out = $out -replace '^#import site$','import site'; Set-Content -Encoding ASCII -Path $p -Value $out } else { $fixed=$lines -replace '^#import site$','import site'; Set-Content -Encoding ASCII -Path $p -Value $fixed }" >nul 2>&1
)

if not exist ".env" copy ".env.example" ".env" >nul
if not exist "data" mkdir "data"

rem Disable console QuickEdit. With it on, clicking anywhere in this window selects
rem text and SUSPENDS the bot until you press Enter or Esc - the classic "terminal got
rem stuck" freeze. Logging is queued so it survives this, but better not to pause at all.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s=(Get-ItemProperty -Path 'HKCU:\Console' -Name QuickEdit -ErrorAction SilentlyContinue); if($s -eq $null -or $s.QuickEdit -ne 0){ New-ItemProperty -Path 'HKCU:\Console' -Name QuickEdit -Value 0 -PropertyType DWORD -Force | Out-Null }" >nul 2>&1

rem Office-safe defaults: localhost only + automatically choose a free port.
set "DASHBOARD_HOST=127.0.0.1"
set "DASHBOARD_PORT=auto"
set "OPEN_BROWSER=true"

echo Portable Python: %PYEXE%
echo Dashboard: dynamic free local port; browser opens automatically.
echo Paper trading only. Press Ctrl+C to stop.
"%PYEXE%" main.py
pause
