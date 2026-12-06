#!/usr/bin/env bash
# Paper-grade canonical experiment runner (Linux/macOS).
#
#   usage:  bash scripts/run_paper_experiments.sh <generator|all> [seed]
#           generator in: transformer vae rnn all
#           seed: 42 / 123 / 2024 (default 42); one seed per invocation
#           recommended: run "all 42", then "all 123", then "all 2024"
#
# DESIGN (see PAPER_PROTOCOL.md):
#   The CAPR outer active-learning loop is the single goal-directed guidance
#   mechanism for EVERY generator:
#     generate 10k raw attempts -> predict Dv/Tdec (posterior median + spread)
#     -> spread-adjusted preference ranking -> select up to 664 new candidates
#        only if they exceed the current incumbent replacement boundary
#     -> replace the same number of lowest-ranked incumbents -> MLE adaptation.
#   No AD gate is used in generation filtering or feedback.
#
# Frozen protocol:
#   * 3 seeds (42,123,2024), 3 preferences (Dv/Balanced/Tdec), 6 rounds
#   * 10,000 raw sampling attempts per generator per preference per round
#   * shared GuacaMol pretraining: full 1,273,104 data SMILES (cached once)
#   * no hard property thresholds; up to 664 replacements, only when new
#     candidates outrank the incumbent boundary; corpus remains 1,329
#   * evaluation on ALL raw attempts of every round
#
# Prerequisites: activate capr_tabpfn and run scripts/train_property_models.sh.
set -euo pipefail
# Fail fast if an old fine-tuning CSV was copied back into the project.
python scripts/verify_finetune_dataset.py
[[ -f models/property_models/dv_model.joblib && -f models/property_models/tdec_model.joblib && -f models/property_models/descriptor_schema.json && -f models/property_models/model_card.json ]] || { echo "Missing TabPFN deployment bundles/schema. Run scripts/train_property_models.sh first." >&2; exit 1; }

GEN="${1:-}"
if [[ -z "$GEN" ]]; then
  echo "usage: bash scripts/run_paper_experiments.sh <transformer|vae|rnn|all> [42|123|2024]"
  exit 1
fi

SEED="${2:-42}"
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "seed must be an integer (recommended: 42, 123, or 2024)" >&2
  exit 1
fi
COMMON=(--rounds 6 --samples 10000 --seeds "$SEED" --device "${DEVICE:-cuda}" --output-dir paper_results)
PRETRAIN=(--pretrain-size 2000000 --epochs 30 --ft-lr 2e-4 --batch 256 --maxlen 220 --top-k 10)

if [[ "${REUSE_PRETRAIN_ONLY:-0}" == "1" ]]; then PRETRAIN+=(--require-pretrained-cache); fi

run_one() {
  case "$1" in
    transformer)
      python -m multigen.cli --generator transformer "${COMMON[@]}" "${PRETRAIN[@]}" --layers 6 --dim 256 --heads 8 ;;
    vae)
      python -m multigen.cli --generator vae "${COMMON[@]}" "${PRETRAIN[@]}" --layers 2 --dim 256 ;;
    rnn)
      python -m multigen.cli --generator rnn "${COMMON[@]}" "${PRETRAIN[@]}" ;;
    *) echo "unknown generator: $1"; exit 1 ;;
  esac
}

if [[ "$GEN" == "all" ]]; then
  for g in transformer vae rnn; do run_one "$g"; done
else
  run_one "$GEN"
fi
