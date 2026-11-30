#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
PYTHON="${PYTHON:-python}"
MODEL_BASE="${MODEL_BASE:-roberta-base}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
TASKS=(tweeteval_offensive tweeteval_sentiment tweeteval_irony tweeteval_stance tweeteval_emotion tweeteval_hate)
mkdir -p "$OUTPUT_ROOT/logs/infomtl_tweeteval"
# InfoMTL (AAAI 2025): Implementation Details and Table 8.
MODE="${MODE:-search}"
case "$MODE" in
    search) ALPHA_VALUES="${ALPHA_VALUES:-0.001 0.01 0.1 1}"; BETA_VALUES="${BETA_VALUES:-0.001 0.01 0.1 1}"; TAU_VALUES="${TAU_VALUES:-0.1 1}"; DROPOUT_VALUES="${DROPOUT_VALUES:-0 0.2}" ;;
    reproduce) ALPHA_VALUES=0.1; BETA_VALUES=0.01; TAU_VALUES=1; DROPOUT_VALUES=0.2 ;;
    *) echo "Unknown MODE: $MODE" >&2; exit 1 ;;
esac
SEEDS="${SEEDS:-0 1 2}"
for alpha in $ALPHA_VALUES; do
for beta in $BETA_VALUES; do
for tau in $TAU_VALUES; do
for dropout in $DROPOUT_VALUES; do
for seed in $SEEDS; do
    run="alpha_${alpha}_beta_${beta}_tau_${tau}_dp_${dropout}_seed_${seed}"
    "$PYTHON" -u main.py \
        --seed "$seed" \
        --pretrained_model_path "$MODEL_BASE" \
        --output_dir "$OUTPUT_ROOT/infomtl_tweeteval/${run}" \
        --fine_tune_task "${TASKS[@]}" \
        --optimizer_name Adamax --patience 3 \
        --lr 5e-5 \
        --weight_decay 0 \
        --warmup_ratio 0.1 \
        --bs 128 \
        --dropout "$dropout" \
        --epochs 20 \
        --max_length 256 \
        --scl_t "$tau" \
        --var_weight "$beta" \
        --infonce_weight "$alpha" \
        --dataset_percentage 1.0 \
        --task_type cls \
        --batch_sampling_flag --save_model_flag \
        > "$OUTPUT_ROOT/logs/infomtl_tweeteval/${run}.log" 2>&1
done
done
done
done
done
