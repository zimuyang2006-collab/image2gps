@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
set "VAL=..\dataset\val.csv"
set "SUM=results_eval.txt"
echo.>> "%SUM%"
echo ===== Local backend check on val set, %date% %time% =====>> "%SUM%"
for /d %%R in (runs\*) do (
  if exist "%%R\model.pt" (
    echo --- %%~nxR ---
    "%VPY%" eval_project_a.py --model "%%R\model.py" --preprocess "%%R\preprocess.py" --weights "%%R\model.pt" --csv "%VAL%" > "%%R\eval.txt" 2>&1
    type "%%R\eval.txt"
    set "D=?" & set "T=?"
    for /f "tokens=2" %%A in ('findstr /C:"avg_distance_m" "%%R\eval.txt"') do set "D=%%A"
    for /f "tokens=2" %%B in ('findstr /C:"total_infer_s" "%%R\eval.txt"') do set "T=%%B"
    echo %%~nxR   avg_distance_m=!D!   total_infer_s=!T!>> "%SUM%"
  )
)
echo.
echo ===== Summary (also saved in v2\%SUM%) =====
type "%SUM%"
pause
