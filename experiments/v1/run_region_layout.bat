@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
"%VPY%" region_layout.py
echo.
echo Done.
pause
