@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
rem  Holdout, augmented: same as v1\run_holdout.bat (D_ho) plus the two v3 augmentations (defaults on):
rem  vegetation recolour (p=0.5) and pasted occluder from another photo (p=0.5).
rem  Trained on dataset_holdout\train.csv (984), val = 96 held-out own photos. Then evaluates retrieval
rem  with v1\eval_retrieval.py.
"%VPY%" train.py --data ..\dataset_holdout --backbone convnext_tiny --head cls --K 40 --out runs\D_ho_aug
if errorlevel 1 ( echo Training failed. & pause & exit /b 1 )
"%VPY%" ..\v1\eval_retrieval.py --run-dir runs\D_ho_aug
echo.
echo Done. Run folder: v3\runs\D_ho_aug  (results: runs\D_ho_aug\eval_retrieval.txt)
pause
