#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
#MODEL_BASE="${MODEL_BASE:-roberta-base}"
MODEL_BASE="${MODEL_BASE:-}"
BENCHMARK="${BENCHMARK:-tweeteval}"
SEED="${SEED:-0}"
: "${CHECKPOINT:?Set CHECKPOINT to the trained epoch.pkl path}"
[[ -f "$CHECKPOINT" ]] || { echo "Checkpoint not found: $CHECKPOINT" >&2; exit 1; }

case "$BENCHMARK" in
    tweeteval)
        TASKS=(tweeteval_offensive tweeteval_sentiment tweeteval_irony tweeteval_stance tweeteval_emotion tweeteval_hate)
        TASK_TYPE=cls
        DROPOUT=0.2
        ;;
    affecteval)
        TASKS=(tweeteval_emotion goemotions emobank emo_ait18_ei_reg)
        TASK_TYPE=multi
        DROPOUT=0
        ;;
    *) echo "Unknown benchmark: $BENCHMARK" >&2; exit 1 ;;
esac

"${PYTHON:-python}" -u main.py \
    --status test \
    --from_checkpoint "$CHECKPOINT" \
    --seed "$SEED" \
    --pretrained_model_path "$MODEL_BASE" \
    --output_dir "${OUTPUT_DIR:-outputs/mtra_${BENCHMARK}/seed_${SEED}}" \
    --fine_tune_task "${TASKS[@]}" \
    --task_type "$TASK_TYPE" \
    --dropout "$DROPOUT" \
    --bs 128 \
    --max_length 256 \
    --mine_weight 1 \
    --mine_latent_dim 128 \
    --mine_merge_flag
