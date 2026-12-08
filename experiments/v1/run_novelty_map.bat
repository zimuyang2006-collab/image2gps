@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
"%VPY%" novelty_map.py
echo.
echo Done.
pause
