#!/usr/bin/env bash
set -euo pipefail

accelerate launch --num_processes=1 -m lmms_eval --model llava   --model_args pretrained="liuhaotian/llava-v1.5-7b"   --tasks mme_llava_prompt  --batch_size 1 --log_samples --log_samples_sufix debug --output_path ./logs/

# Example observation from an eight-GPU, batch-size-one run:
# model: llava-hf/llava-1.5-7b-hf
# task: mme_llava_prompt
# exact_match: 1873

accelerate launch --num_processes=8 --main_process_port 12345 -m lmms_eval --model qwen_vl   --model_args pretrained="Qwen/Qwen-VL"   --tasks mme  --batch_size 1 --log_samples --log_samples_suffix debug --output_path ./logs/
