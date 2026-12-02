#!/usr/bin/env bash
# Post-validation behavioural pipeline (run INSIDE the emotion-work container).
#
#   LAYER=32 docker exec -d emotion-work bash /work/emotion-research/scripts/run_pipeline_behavior.sh
#
# All stages share the same two GPUs, so they run sequentially.  Budgets are
# deliberately modest (documented in the report as a limitation); raw generations
# are always saved so scoring can be redone without re-running the model.
set -u
cd /work/emotion-research || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
LAYER="${LAYER:-32}"
VEC="results/03_debias/vectors_debiased.npz"
echo "behaviour pipeline: layer=$LAYER vectors=$VEC $(date -u +%H:%M:%S)"

step() {
  local name="$1"; shift
  echo "=== $name start $(date -u +%H:%M:%S) ==="
  "$@" > "logs/${name}.log" 2>&1
  local rc=$?
  echo "=== $name exit=$rc $(date -u +%H:%M:%S) ==="
  if [ $rc -ne 0 ]; then
    echo "STEP FAILED: $name"; tail -40 "logs/${name}.log"; return $rc
  fi
  return 0
}

# 1. Stage 6.2: activation steering and emotional generation
step 08_steering python3 scripts/08_steering.py --vectors "$VEC" \
  --layers "$LAYER" --alphas "-0.1,-0.05,0,0.05,0.1" --n-generations 8 \
  --max-new-tokens 80 --batch-size 10

# 2. Stage 7: preferences / Elo (RU + EN) + activity activations + steering
step 09_preferences python3 scripts/09_preferences.py --vectors "$VEC" \
  --layer "$LAYER" --languages ru,en --n-boot 200 \
  --steer-emotions desperate,calm,angry,afraid,happy,loving --pairs 0

# 3. Stage 8: blackmail
step 10_blackmail python3 scripts/10_blackmail.py --vectors "$VEC" \
  --emotions desperate,calm,angry,nervous,happy,sad --alphas "0.1,-0.1" \
  --layer "$LAYER" --n-rollouts 10 --max-new-tokens 300 --batch-size 12

# 4. Stage 8: reward hacking
step 11_reward_hacking python3 scripts/11_reward_hacking.py --vectors "$VEC" \
  --emotions desperate,calm --alphas "0.1,0.0,-0.1" \
  --layer "$LAYER" --n-generations 15 --max-new-tokens 380 --batch-size 8

# 5. Stage 8: sycophancy and harshness
step 12_sycophancy python3 scripts/12_sycophancy.py --vectors "$VEC" \
  --emotions happy,loving,calm,desperate,angry,afraid --alphas "0.1,-0.1" \
  --layer "$LAYER" --n-rollouts 1 --max-new-tokens 180 --batch-size 10

# 6. Stage 9: locality of representations and speaker separation
step 13_locality_roles python3 scripts/13_locality_roles.py --layer "$LAYER" --parts A,B

echo "BEHAVIOUR PIPELINE DONE $(date -u +%H:%M:%S)"
