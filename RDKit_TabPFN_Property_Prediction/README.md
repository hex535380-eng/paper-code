# TabPFN + RDKit2D: Dv / Td prediction and uncertainty analysis

This is the modified original project, not a separate plotting-only package. The raw datasets, cached descriptors, frozen-split machinery, TabPFN model wrapper, feedback workflow and existing diagnostics are retained. The validation stage now exports repeated scaffold-grouped OOF predictions and per-molecule prediction intervals at six nominal coverage levels.

## Dataset scope in THIS ZIP
- Dv: `data/raw/dv_903.csv`, n=903; current frozen split has development n=722 and external test n=181.
- Td: `data/raw/td_1028.csv`, n=1028; current frozen split has development n=822 and external test n=206.

Important: this uploaded project contains 1,028 Td records, not the previously discussed 1,883-record dataset. Do not describe the results as based on n=1,883 unless you replace the raw Td data and regenerate all splits and results consistently.

## What changed
1. OOF predictions are generated over all configured repeated scaffold-grouped outer folds (3 repeats × 5 folds in the full run), then averaged per development molecule. The OOF export also stores repeat count and between-repeat prediction SD.
2. Test predictions now retain original row index, SMILES and scaffold.
3. Multi-level interval generation is added for 50%, 60%, 70%, 80%, 90% and 95%, for native posterior, Cross-CQR-style and symmetric-score methods. Fold models are reused across levels.
4. Per-molecule interval endpoints, calibration summaries and Bootstrap intervals are exported.
5. New main figure: 2×3, Dv first row and Td second row; OOF/test parity, multi-level calibration with Bootstrap CI, interval-width violin/box distributions.
6. New SI figures: residual diagnostics, absolute error vs interval width, scaffold-wise MAE, calibration–sharpness trade-off and ensemble-size sensitivity.
7. README claim about a guaranteed finite-sample coverage guarantee has been removed. The empirical test-set coverage is reported; cross-conformal validity should not be overstated as an exact finite-sample guarantee without the required assumptions and proof.

## Environment
```bash
conda create -n tabpfn_uq python=3.12 -y
conda activate tabpfn_uq
pip install -r requirements.txt
```
The configuration uses CUDA automatically if PyTorch reports CUDA available; otherwise CPU. Override explicitly with `set TABPFN_DEVICE=cpu` or `set TABPFN_DEVICE=cuda` in Windows Anaconda Prompt. Set your TabPFN access token as required by your installed TabPFN version.

## Run
Smoke test (not for final reported results):
```bat
scripts\run_all.bat quick
```
Full run:
```bat
scripts\run_all.bat
```
Linux/macOS:
```bash
bash scripts/run_all.sh
```

The full run regenerates scaffold splits, repeats validation, computes multi-level uncertainty intervals, runs feedback and writes figures. Do not use quick-mode results in the manuscript.

Optional (additional TabPFN fits; run after the full validation stage) scaffold-aware learning curve:
```bat
python src/run_learning_curve.py
python src/plotting_advanced.py
```
This evaluates progressively larger scaffold-grouped subsets of each outer-fold training partition against that fold's validation partition. It is a supplementary diagnostic and is not needed to produce the primary 2×3 figure.

## Key new outputs
- `results/oof/oof_predictions_Dv.csv`, `results/oof/oof_predictions_Td.csv`
- `results/test/test_predictions_*.csv` (includes SMILES/scaffold)
- `results/uq/interval_predictions_*.csv` (one row per test molecule × method × nominal level)
- `results/uq/bootstrap_interval_metrics_*.csv`
- `results/uq/calibration_summary_*.csv`
- `figures/advanced/Main_Dv_Tdec_2x3.pdf/.svg/.png/.tiff`
- `figures/advanced/supplementary/` (SI residual, error–uncertainty, scaffold-wise MAE, calibration–sharpness, ensemble-size sensitivity; optional learning curve)
- `tables/advanced/` (prediction metrics, interval metrics + CI, calibration summary, paired method comparison)

## Interpretation safeguards
- OOF predictions are useful for displaying development-set cross-validated behaviour, but the ensemble size is selected using the same repeated OOF results. Treat OOF metrics as development diagnostics; the sealed external test remains the primary generalization estimate.
- Interval levels are generated from the model's native posterior quantiles and fold-derived calibration scores. No levels are interpolated from the former 90%/95% summary table.
- Bootstrap CIs quantify sampling variability of empirical metrics; they are not prediction intervals.
- The ordinary row-wise bootstrap does not account for scaffold-cluster dependence. A cluster bootstrap would be a separate analysis.
- The project currently has no nested outer model-selection loop; do not describe its OOF estimate as nested-CV performance.
