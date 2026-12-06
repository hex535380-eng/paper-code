# CAPR molecular generation: RNN / VAE / Transformer

This is the **three-generator** edition of the uploaded integrated CAPR–TabPFN project. The custom `categorical_graph` branch and its graph-specific pretraining, command-line flags and tests have been removed. The remaining generator, TabPFN predictor, CAPR decision/feedback and SAScore annotation algorithms are not redesigned.

> **New fine-tuning data (2026-11-24):** R1 has **1,329 unique molecules** from the user-provided 1,456-record `emsmiles.csv`; the update allows at most **664 replacements per round**. See [NEW_FINETUNE_DATA_AND_PRETRAIN_REUSE.md](NEW_FINETUNE_DATA_AND_PRETRAIN_REUSE.md) for how to reuse old weights without rerunning pretraining.


## Models and data

| Role | Input or implementation |
| --- | --- |
| RNN | `external/RNN_generation` backend, existing supplied vocabulary and pretrained checkpoint |
| Transformer | GuacaMol pretraining followed by domain fine-tuning |
| VAE | GuacaMol pretraining followed by domain fine-tuning |
| Common initial domain dataset | `external/RNN_generation/data/emsmiles.csv`: 1,456 rows -> 1,329 distinct canonical non-stereochemical SMILES |
| GuacaMol dataset | `external/RNN_generation/data/guacamol_train.csv`: 1,273,104 data rows + header |
| Property prediction | TabPFN bundles created locally by `scripts/train_property_models.bat` (NOT included as ready-made weights) |

The three generators use the same **initial molecular corpus**, not the same network weights or training implementation. RNN may be overridden with `--rnn-csv`; Transformer/VAE use `--train-csv`. Once feedback begins, each architecture–preference track has an independently updated corpus. For VAE/Transformer, every round starts from the saved pretraining cache and fine-tunes using that round's current corpus; model parameters are not continuously carried over from the previous round.

## Windows quick start (after reading full guide)

```bat
conda create -n capr_tabpfn python=3.12 -y
conda activate capr_tabpfn
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install -r property_model\requirements.txt
set TABPFN_DEVICE=cuda
scripts\train_property_models.bat
python -m unittest discover -s multigen_tests -v
scripts\run_paper_experiments.bat all 42
```

If your environment already has a compatible PyTorch CUDA wheel, retain it; the CUDA 12.6 index is an installation example, **not** a statement that your NVIDIA driver uses CUDA 12.6. TabPFN access/authentication may require local account configuration. See the complete guide for checks.

Run the two additional seeds independently when needed:

```bat
scripts\run_paper_experiments.bat all 123
scripts\run_paper_experiments.bat all 2024
```

Or select a single generator:

```bat
scripts\run_paper_experiments.bat transformer 42
scripts\run_paper_experiments.bat vae 42
scripts\run_paper_experiments.bat rnn 42
```

Linux (with CUDA configured):

```bash
bash scripts/run_paper_experiments.sh all 42
```

## Core protocol

Six rounds; each generator × preference (Dv, Balanced, Tdec) uses 10,000 *raw* sampling attempts per round; starting corpus 1,329; at most 664 candidate replacements per round if candidates outrank the current replacement boundary. Prediction uses TabPFN `Dv` and `Tdec`; an uncertainty-derived Gaussian-equivalent spread is used as a conservative rank adjustment. SAScore is a reported structural descriptor, **not** a CAPR objective. No additional Dv/Tdec numerical constraints or applicability-domain gate are enabled in the supplied main-run script.

## Output layout

```text
paper_results/
  rnn/seed_42/{Dv,Balanced,Tdec}/...
  transformer/seed_42/{Dv,Balanced,Tdec}/...
  vae/seed_42/{Dv,Balanced,Tdec}/...
  master_metrics_comparison.csv
  master_final_round_comparison.csv
  master_benchmark_comparison.csv
```

Per-track files include `all_rounds_raw_attempts.csv`, `all_rounds_predictions.csv`, `all_rounds_capr_ranked.csv`, `all_rounds_replacement_eligible.csv`, `all_rounds_feedback_selected.csv`, `roundwise_metrics.csv` and `roundwise_benchmark.csv`. They are **generated on execution**; they are not shipped experimental results.

## Verification and limits

```bat
python -m compileall -q multigen src scripts property_model\src
python -m unittest discover -s multigen_tests -v
python -m multigen.cli --help
```

Full TabPFN training, GPU pretraining and six-round generation require substantial compute and have not been rerun on this machine solely as part of removing the graph branch. Keep an environment snapshot (`python -m pip freeze > environment_freeze.txt`) and check model-bundle RDKit/descriptor compatibility before generation. This ZIP contains the original input datasets and RNN backend, but **not** the locally trained TabPFN deployment bundles or full newly generated molecular results.


### Mandatory data-integrity check

Run `python scripts/verify_finetune_dataset.py` from the project root before generation. The standard Windows/Linux experiment scripts execute it automatically. It verifies both active and archived fine-tuning CSVs against the original uploaded file's SHA-256 and checks the expected 1,456 -> 1,329 corpus counts. **Do not overwrite `external/RNN_generation/data/emsmiles.csv` with an older file.** The obsolete duplicate `data/uploaded/d6a6ed6d_emsmiles_csv` has been deleted; `data/uploaded/520d922d_m-smiles-chushi_csv` is a separate, non-default upload and is intentionally retained.

The bundled upstream RNN `record/gutl-0050-12.2942.pth` is historically fine-tuned on the earlier 778-record set, even though the **current new fine-tuning CSV is fully replaced**. It cannot be converted into a fresh pure-pretraining checkpoint by simply changing CSV files.
