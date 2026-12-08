@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
echo [1/3] smoke test (about 1 minute, no training)
"%VPY%" smoke_test.py
if errorlevel 1 ( echo Smoke test FAILED - send me the red text. & pause & exit /b 1 )
echo [2/3] training the full four-layer model
"%VPY%" train.py --out runs\v2_full
echo [3/3] local backend check
call eval_all.bat
rem  Ablations to run later (one switch each, compare with v2_full):
rem "%VPY%" train.py --no-weightmap   --out runs\v2_abl_no_weightmap
rem "%VPY%" train.py --no-transformer --out runs\v2_abl_no_transformer
rem "%VPY%" train.py --no-offset      --out runs\v2_abl_no_offset
rem "%VPY%" train.py --no-mask        --out runs\v2_abl_no_mask
