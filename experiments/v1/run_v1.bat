@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
set "VAL=..\dataset\val.csv"
rem  Ablation ladder: each run changes one thing vs the previous one
"%VPY%" train.py --backbone resnet18      --head reg --no-aug --out runs\A_r18_reg_noaug
"%VPY%" train.py --backbone resnet18      --head reg          --out runs\B_r18_reg_aug
"%VPY%" train.py --backbone convnext_tiny --head reg          --out runs\C_cnxt_reg_aug
"%VPY%" train.py --backbone convnext_tiny --head cls --K 40   --out runs\D_cnxt_cls_aug
echo.
call eval_all.bat
