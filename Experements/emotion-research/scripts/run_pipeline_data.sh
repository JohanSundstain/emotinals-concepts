#!/usr/bin/env bash
# Post-extraction GPU data pipeline (run INSIDE the emotion-work container).
#
#   docker exec -d emotion-work bash /work/emotion-research/scripts/run_pipeline_data.sh
#
# Steps are sequential because they share the two GPUs.  Every step writes its
# own log in logs/ and its own artefacts; if a step fails the chain stops and the
# log shows the error.
set -u
cd /work/emotion-research || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

step() {
  local name="$1"; shift
  echo "=== $name start $(date -u +%H:%M:%S) ==="
  "$@" > "logs/${name}.log" 2>&1
  local rc=$?
  echo "=== $name exit=$rc $(date -u +%H:%M:%S) ==="
  if [ $rc -ne 0 ]; then
    echo "STEP FAILED: $name"
    tail -30 "logs/${name}.log"
    exit $rc
  fi
}

# 1. Stage 2: emotion vectors from the streamed extraction sums (CPU)
step 02_build_vectors python3 scripts/02_build_vectors.py

# 2. Stage 4-prep: model-generated validation corpus (GPU, ~2 min)
step 07b_generate_validation python3 scripts/07b_generate_with_model.py \
    --what validation --n-per-emotion 2 --max-new-tokens 240 --batch-size 16

# 3. Stage 4-prep: residual-stream activations of all evaluation corpora (GPU, ~5 min)
INPUTS="neutral=data/neutral/neutral.jsonl,validation=data/validation/validation_generated.jsonl"
if [ -f data/validation/goemotions_ru.jsonl ]; then
  INPUTS="$INPUTS,goemotions_ru=data/validation/goemotions_ru.jsonl"
fi
if [ -f data/validation/goemotions_en.jsonl ]; then
  INPUTS="$INPUTS,goemotions_en=data/validation/goemotions_en.jsonl"
fi
step 01b_extract_corpora python3 scripts/01b_extract_corpora.py --inputs "$INPUTS" --batch-size 32

# 4. Stage 3: PCA debiasing with the neutral corpus (CPU)
step 03_debias python3 scripts/03_debias.py

# 5. Stage 4: validation metrics (CPU)
step 04_validation python3 scripts/04_validation.py

echo "DATA PIPELINE DONE $(date -u +%H:%M:%S)"
