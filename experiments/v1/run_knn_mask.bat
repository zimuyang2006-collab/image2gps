@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
if exist "..\submission_knn_mask" ( echo ..\submission_knn_mask already exists - skipping build. ) else (
  "%VPY%" build_knn_mask_submission.py
  if errorlevel 1 ( echo BUILD FAILED - send me the red text. & pause & exit /b 1 )
)
rem teacher's evaluator on the 10 course samples, exactly as the leaderboard loads the files
"%VPY%" eval_project_a.py --model ..\submission_knn_mask\model.py --preprocess ..\submission_knn_mask\preprocess.py --weights ..\submission_knn_mask\model.pt --csv "..\5190 final template\train\metadata.csv"
pause
