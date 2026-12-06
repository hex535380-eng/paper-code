# SMILES ML Studio

A Flask-based interactive platform for general SMILES-to-property machine-learning workflows.

## Core capabilities

- Upload a CSV file containing a SMILES column and one target property column.
- Clean and canonicalize SMILES.
- Compute five molecular representations:
  - RDKit2D descriptors
  - MACCS keys
  - Morgan2048 fingerprints
  - AtomPair2048 fingerprints
  - TopologicalTorsion2048 fingerprints
- Benchmark up to 27 regression models.
- Optional hyperparameter tuning.
- Optional model interpretation and reliability checks:
  - Native feature importance
  - SHAP summary plot
  - Y-randomization
  - Applicability domain analysis
  - Scaffold split validation
- Save the best model and use it for external SMILES prediction.

## Recommended environment

RDKit is more reliable through conda than pip, especially on Windows.

```bash
conda create -n smiles_ml python=3.10 -y
conda activate smiles_ml
conda install -c conda-forge rdkit -y
pip install -r requirements.txt
```

If RDKit is already installed through conda, installing `rdkit-pypi` again is not necessary.

## Run

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Notes

The current version uses an in-memory task tracker and a local background thread. This is suitable for local use and laboratory demos. For multi-user deployment, replace the thread runner with Celery/RQ + Redis and store task status in a database.
