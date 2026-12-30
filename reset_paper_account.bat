@echo off
cd /d "%~dp0"
echo This deletes the paper account, open paper positions and trade history.
set /p OK="Type YES to continue: "
if /I not "%OK%"=="YES" exit /b
del /q data\paper_*.db data\paper_*.db-wal data\paper_*.db-shm data\paper.db 2>nul
echo Paper account reset. It restarts with PAPER_STARTING_CAPITAL from .env on next start.
pause
