#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
PYTHON="${PYTHON:-python}"
MODEL_BASE="${MODEL_BASE:-roberta-base}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
TASKS=(tweeteval_offensive tweeteval_sentiment tweeteval_irony tweeteval_stance tweeteval_emotion tweeteval_hate)
mkdir -p "$OUTPUT_ROOT/logs/mtra_tweeteval"
# Appendix B.4: search beta and epsilon; Table 10: final beta=1, epsilon=5.
MODE="${MODE:-search}"
case "$MODE" in
    search) BETA_VALUES="${BETA_VALUES:-0.1 1 2}"; EPSILON_VALUES="${EPSILON_VALUES:-1 5}" ;;
    reproduce) BETA_VALUES=1; EPSILON_VALUES=5 ;;
    *) echo "Unknown MODE: $MODE" >&2; exit 1 ;;
esac
SEEDS="${SEEDS:-0 1 2}"
for beta in $BETA_VALUES; do
for epsilon in $EPSILON_VALUES; do
for seed in $SEEDS; do
    run="beta_${beta}_eps_${epsilon}_seed_${seed}"
    "$PYTHON" -u main.py \
        --seed "$seed" \
        --pretrained_model_path "$MODEL_BASE" \
        --output_dir "$OUTPUT_ROOT/mtra_tweeteval/${run}" \
        --fine_tune_task "${TASKS[@]}" \
        --optimizer_name Adamax --patience 3 \
        --lr 5e-5 \
        --weight_decay 0 \
        --warmup_ratio 0.1 \
        --bs 128 \
        --dropout 0.2 \
        --epochs 20 \
        --max_length 256 \
        --mine_weight "$beta" \
        --mine_latent_dim 128 \
        --at_rate 1 \
        --at_epsilon "$epsilon" \
        --dataset_percentage 1.0 \
        --task_type cls \
        --batch_sampling_flag --save_model_flag --mine_merge_flag --log_scale_flag --log_scale_flag2 --at_emb_names word_embedding \
        > "$OUTPUT_ROOT/logs/mtra_tweeteval/${run}.log" 2>&1
done
done
done
