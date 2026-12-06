@echo off
REM ===========================================================================
REM Paper-grade canonical experiment runner (Windows).
REM
REM   usage:  scripts\run_paper_experiments.bat <generator^|all> [seed]
REM           generator in: transformer vae rnn all
REM           seed: 42 / 123 / 2024 (default 42); run one seed per invocation
REM           recommended: run "all 42", then "all 123", then "all 2024"
REM
REM DESIGN (see PAPER_PROTOCOL.md):
REM   The CAPR outer active-learning loop is the single goal-directed guidance
REM   mechanism for EVERY generator:
REM     generate 10k raw attempts -> predict Dv/Tdec (posterior median + spread)
REM     -> spread-adjusted preference ranking -> select up to 664 new candidates
REM        only if they exceed the current incumbent replacement boundary
REM     -> replace the same number of lowest-ranked incumbents -> MLE adaptation.
REM   No AD gate is used in generation filtering or feedback.
REM
REM Frozen protocol:
REM   * 3 seeds (42,123,2024), 3 preferences (Dv/Balanced/Tdec), 6 rounds
REM   * 10,000 raw sampling attempts per generator per preference per round
REM   * shared GuacaMol pretraining: full 1,273,104 data SMILES (cached once)
REM   * no hard property thresholds; up to 664 replacements, only when new
REM     candidates outrank the incumbent boundary; corpus remains 1,329
REM   * evaluation on ALL raw attempts of every round
REM
REM Prerequisites:
REM   1) conda env capr_tabpfn active
REM   2) run scripts\train_property_models.bat and confirm the smoke test passes
REM
setlocal
REM Verify the active new fine-tuning CSV before any GPU execution.
python scripts\verify_finetune_dataset.py || exit /b 1
if not exist "models\property_models\dv_model.joblib" (echo Missing TabPFN Dv model. Run scripts\train_property_models.bat first. & exit /b 1)
if not exist "models\property_models\tdec_model.joblib" (echo Missing TabPFN Tdec model. Run scripts\train_property_models.bat first. & exit /b 1)
if not exist "models\property_models\descriptor_schema.json" (echo Missing TabPFN descriptor schema. Run scripts\train_property_models.bat first. & exit /b 1)
if not exist "models\property_models\model_card.json" (echo Missing TabPFN model card. Run scripts\train_property_models.bat first. & exit /b 1)
if "%~1"=="" (
  echo usage: scripts\run_paper_experiments.bat ^<transformer^|vae^|rnn^|all^> [42^|123^|2024]
  exit /b 1
)

set SEED=%~2
if "%SEED%"=="" set SEED=42
set COMMON=--rounds 6 --samples 10000 --seeds %SEED% --device cuda --output-dir paper_results
set CACHE_ONLY=
if /I "%REUSE_PRETRAIN_ONLY%"=="1" set CACHE_ONLY=--require-pretrained-cache
set PRETRAIN=%CACHE_ONLY% --pretrain-size 2000000 --epochs 30 --ft-lr 2e-4 --batch 256 --maxlen 220 --top-k 10

if /I "%~1"=="transformer" (
  python -m multigen.cli --generator transformer %COMMON% %PRETRAIN% --layers 6 --dim 256 --heads 8 || exit /b 1
) else if /I "%~1"=="vae" (
  python -m multigen.cli --generator vae %COMMON% %PRETRAIN% --layers 2 --dim 256 || exit /b 1
) else if /I "%~1"=="rnn" (
  python -m multigen.cli --generator rnn %COMMON% %PRETRAIN% || exit /b 1
) else if /I "%~1"=="all" (
  python -m multigen.cli --generator transformer %COMMON% %PRETRAIN% --layers 6 --dim 256 --heads 8 || exit /b 1
  python -m multigen.cli --generator vae         %COMMON% %PRETRAIN% --layers 2 --dim 256 || exit /b 1
  python -m multigen.cli --generator rnn         %COMMON% %PRETRAIN% || exit /b 1
) else (
  echo unknown generator: %~1
  exit /b 1
)

endlocal
