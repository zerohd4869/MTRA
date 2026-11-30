#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
PYTHON="${PYTHON:-python}"
MODEL_BASE="${MODEL_BASE:-roberta-base}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
TASKS=(tweeteval_emotion goemotions emobank emo_ait18_ei_reg)
mkdir -p "$OUTPUT_ROOT/logs/vipmtl_affecteval"
# VIP-MTL (ACL 2025): Section 4.1 and Table 8.
MODE="${MODE:-search}"
case "$MODE" in
    search) BETA_VALUES="${BETA_VALUES:-0.001 0.01 0.1}"; GAMMA_CLS_VALUES="${GAMMA_CLS_VALUES:-1 10}"; GAMMA_REG_VALUES="${GAMMA_REG_VALUES:-0.1 1}" ;;
    reproduce) BETA_VALUES=0.001; GAMMA_CLS_VALUES=10; GAMMA_REG_VALUES=0.1 ;;
    *) echo "Unknown MODE: $MODE" >&2; exit 1 ;;
esac
SEEDS="${SEEDS:-0 1 2}"
for beta in $BETA_VALUES; do
for gamma_cls in $GAMMA_CLS_VALUES; do
for gamma_reg in $GAMMA_REG_VALUES; do
for seed in $SEEDS; do
    run="beta_${beta}_gcls_${gamma_cls}_greg_${gamma_reg}_seed_${seed}"
    "$PYTHON" -u main.py \
        --seed "$seed" \
        --pretrained_model_path "$MODEL_BASE" \
        --output_dir "$OUTPUT_ROOT/vipmtl_affecteval/${run}" \
        --fine_tune_task "${TASKS[@]}" \
        --optimizer_name Adamax --patience 3 \
        --lr 5e-5 \
        --weight_decay 0 \
        --warmup_ratio 0.1 \
        --bs 128 \
        --dropout 0 \
        --epochs 20 \
        --max_length 256 \
        --var_weight "$beta" \
        --dataset_percentage 1.0 \
        --task_type multi \
        --task_uncertainty_weight "$gamma_cls" \
        --task_uncertainty_weight2 "$gamma_reg" \
        --batch_sampling_flag --save_model_flag --task_weight_flag3 \
        > "$OUTPUT_ROOT/logs/vipmtl_affecteval/${run}.log" 2>&1
done
done
done
done
