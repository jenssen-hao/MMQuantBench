#!/bin/bash

# Step 2: Train modality-aware scales and evaluate (W4A8 configuration)
# This script trains the modality-aware quantization scales using MAS-Quant algorithm
# and evaluates the quantized model on multimodal benchmarks.

# Configuration
MODEL_PATH="/path/to/Qwen2.5-VL-3B-Instruct"  # Change this to your model path
WBITS=4  # Weight quantization bits
ABITS=8  # Activation quantization bits
EPOCHS=2  # Training epochs
GPU_ID=0  # GPU device ID
OUTPUT_DIR="./outputs_vl"
DATA_CACHE_DIR="${DATA_CACHE_DIR:-./data_cache}"

# Set inference mode to use split scales (modality-aware)
export inference_mode="split_scales"

echo "========================================="
echo "Training MAS-Quant W${WBITS}A${ABITS}"
echo "========================================="
echo "Model: ${MODEL_PATH}"
echo "Quantization: W${WBITS}A${ABITS}"
echo "Epochs: ${EPOCHS}"
echo "Inference Mode: ${inference_mode}"
echo "========================================="

# Create necessary directories
mkdir -p "${DATA_CACHE_DIR}" ${OUTPUT_DIR}

# Training and evaluation
CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
    --model ${MODEL_PATH} \
    --mode train \
    --epochs ${EPOCHS} \
    --wbits ${WBITS} \
    --abits ${ABITS} \
    --let \
    --loss_multi_modal_mae_alpha \
    --dataset-type text-vision \
    --nsamples 128 \
    --cache_dir "${DATA_CACHE_DIR}" \
    --output_dir ${OUTPUT_DIR} \
    --symmetric \
    --group_size 0 \
    --tasks_multimodal textvqa,scienceqa \
    --limit_multimodal 0.1

echo "========================================="
echo "Training and evaluation completed!"
echo "Quantized parameters saved to: ${OUTPUT_DIR}"
echo "========================================="
