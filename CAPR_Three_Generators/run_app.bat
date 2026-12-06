@echo off
REM Windows launcher for RT-RNN-CAPR Studio
REM Keeps the Flask server in a single process and avoids duplicate OpenMP runtime aborts.
set KMP_DUPLICATE_LIB_OK=TRUE
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
python app.py
pause
