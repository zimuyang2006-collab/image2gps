@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
"%VPY%" region_relation.py
echo.
echo Done.
pause
