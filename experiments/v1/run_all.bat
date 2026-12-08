@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
rem  Final model: same settings as D, trained on ALL our 1080 photos (old train + old val).
rem  val.csv = the 10 course sample photos (Sept 2024), NOT in train: a small held-out test-like check.
"%VPY%" train.py --data ..\dataset_all --backbone convnext_tiny --head cls --K 40 --out runs\D_all
echo.
echo Done. Files to upload are in v1\runs\D_all (model.py, preprocess.py, model.pt)
pause
