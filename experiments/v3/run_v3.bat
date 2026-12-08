@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
rem Same as D_all (convnext_tiny, 40-region head, all 1080 own photos, val = 10 course samples)
rem plus two augmentations: vegetation recolour (p=0.5) and pasted occluder from another photo (p=0.5).
"%VPY%" train.py --data ..\dataset_all --backbone convnext_tiny --head cls --K 40 --out runs\D_all_aug
echo.
echo Done. Run folder: v3\runs\D_all_aug
pause
