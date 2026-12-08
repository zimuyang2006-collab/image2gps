@echo off
setlocal
cd /d "%~dp0"
set "VPY=..\.venv5190\Scripts\python.exe"
if not exist "%VPY%" ( echo Run ..\setup_env.bat first. & pause & exit /b 1 )
rem 1) build ..\submission_knn from runs\D_all (+ self-test on the 10 course samples)
"%VPY%" build_knn_submission.py
if errorlevel 1 ( echo BUILD FAILED - send me the red text. & pause & exit /b 1 )
rem 2) teacher's evaluator on the 10 course samples, exactly as the leaderboard loads the files
"%VPY%" eval_project_a.py --model ..\submission_knn\model.py --preprocess ..\submission_knn\preprocess.py --weights ..\submission_knn\model.pt --csv "..\5190 final template\train\metadata.csv"
pause
