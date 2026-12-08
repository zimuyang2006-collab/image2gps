@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
set "DS=..\dataset"
echo === v0: course baseline (ResNet-18) trained on my own photos ===
"%VPY%" train.py --train-dir "%DS%\train.csv" --val-dir "%DS%\val.csv" --epochs 10 --output model.pth
if errorlevel 1 ( pause & exit /b 1 )
echo === Local backend check on val set (this is the number to compare against) ===
"%VPY%" eval_project_a.py --model model.py --preprocess preprocess.py --weights model.pth --csv "%DS%\val.csv"
pause
