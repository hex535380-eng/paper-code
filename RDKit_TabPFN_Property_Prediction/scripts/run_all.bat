@echo off
REM Full pipeline. Run from Anaconda Prompt after activating the environment.
setlocal
cd /d "%~dp0.."
if "%TABPFN_TOKEN%"=="" echo [warn] TABPFN_TOKEN not set; TabPFN may fail to load weights.
set QFLAG=
if /I "%1"=="quick" set QFLAG=--quick

echo === [1/5] Freeze scaffold-grouped splits ===
python src\make_splits.py || goto :err
echo === [2/5] Repeated OOF, external test, multi-level conformal UQ, OOD and Y-scrambling ===
python src\run_validation.py %QFLAG% || goto :err
echo === [3/5] Uncertainty-driven active feedback ===
python src\run_feedback.py %QFLAG% || goto :err
echo === [4/5] Existing diagnostic figures ===
python src\plotting.py || goto :err
echo === [5/5] Expanded NC-style figures and statistical tables ===
python src\plotting_advanced.py || goto :err
echo All stages finished. See results\oof, results\uq, tables\advanced and figures\advanced.
goto :eof
:err
echo *** ERROR: see traceback above. ***
exit /b 1
