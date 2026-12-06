@echo off
REM Ablation runs for one generator (default: transformer). Each run writes to
REM its own output directory; compare them with scripts/compare_runs.py.
set GEN=%1
if "%GEN%"=="" set GEN=transformer
set BASE=python -m multigen.cli --generator %GEN% --rounds 6 --samples 500 --epochs 30 --device cuda --pretrain-size 1273105

%BASE% --output-dir capr_al_results_ablation_full
%BASE% --no-capr --output-dir capr_al_results_ablation_no_capr
%BASE% --no-feedback --output-dir capr_al_results_ablation_no_feedback
%BASE% --no-pretrain --output-dir capr_al_results_ablation_no_pretrain
%BASE% --feedback-fraction 0.25 --output-dir capr_al_results_ablation_feedback25

python scripts\compare_runs.py --dirs capr_al_results_ablation_full capr_al_results_ablation_no_capr capr_al_results_ablation_no_feedback capr_al_results_ablation_no_pretrain capr_al_results_ablation_feedback25 --out ablation_comparison.csv
