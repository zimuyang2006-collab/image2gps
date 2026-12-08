@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
rem  Holdout baseline: same settings as D_all (convnext_tiny, 40-region head), trained on the 984 photos of
rem  dataset_holdout\train.csv. val.csv = 96 held-out own photos (14 whole stations), so the "val" printed
rem  during training is the holdout (region-head output). Then evaluates retrieval (eval_retrieval.py).
"%VPY%" train.py --data ..\dataset_holdout --backbone convnext_tiny --head cls --K 40 --out runs\D_ho
if errorlevel 1 ( echo Training failed. & pause & exit /b 1 )
"%VPY%" eval_retrieval.py --run-dir runs\D_ho
echo.
echo Done. Run folder: v1\runs\D_ho  (results: runs\D_ho\eval_retrieval.txt)
pause
