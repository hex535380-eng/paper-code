@echo off
setlocal
cd /d "%~dp0..\property_model"
if "%TABPFN_DEVICE%"=="" set TABPFN_DEVICE=cuda

echo [1/3] Rebuild deterministic scaffold-grouped splits from the bundled 903/1028 datasets
python src\make_splits.py || goto :err
echo [2/3] Full TabPFN validation: repeated scaffold OOF, sealed external test, UQ and diagnostics
python src\run_validation.py --targets Td Dv || goto :err
echo [3/3] Fit deployment models on all curated labelled records and export to main project
python src\export_generator_models.py --targets Td Dv --output-dir ..\models\property_models || goto :err
cd ..
python -c "from src.properties.predictor import predict_properties; import pandas as pd; x=predict_properties(pd.DataFrame({'SMILES':['CCO','c1ccccc1']}),models_dir='models/property_models'); print(x[['canonical_smiles','Dv_pred','Tdec_pred','Dv_std','Tdec_std']].to_string(index=False))" || goto :err
echo Property model training, export, reload and prediction smoke test completed.
goto :eof
:err
echo *** PROPERTY MODEL PIPELINE FAILED. See traceback above. ***
exit /b 1
