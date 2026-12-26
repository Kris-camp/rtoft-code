#!/usr/bin/env bash
set -euo pipefail

# Example: CoLA, RTOFT-B with the drift trigger, DeBERTaV3-base.

python run_glue.py \
  --model_name_or_path microsoft/deberta-v3-base \
  --task_name cola \
  --do_train True \
  --do_eval True \
  --max_seq_length 64 \
  --per_device_train_batch_size 32 \
  --per_device_eval_batch_size 32 \
  --learning_rate 4e-4 \
  --cls_learning_rate 5e-4 \
  --weight_decay 0.0 \
  --num_train_epochs 20 \
  --warmup_ratio 0.1 \
  --lr_scheduler_type linear \
  --output_dir outputs/cola_rtoft_b32_tau0.10_lr4e-4_seed42 \
  --overwrite_output_dir True \
  --logging_strategy epoch \
  --evaluation_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 1 \
  --load_best_model_at_end True \
  --metric_for_best_model eval_matthews_correlation \
  --greater_is_better True \
  --report_to none \
  --seed 42 \
  --peft_name rtoft \
  --rtoft_block_size 32 \
  --rtoft_tau 0.10 \
  "$@"
