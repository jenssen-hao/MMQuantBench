#!/bin/bash

# Step 1: Generate activation scales for Qwen2.5-VL model
# This script calculates the activation distribution statistics from calibration data
# which will be used to initialize the modality-aware scales in the quantization process.

# Configuration
MODEL_PATH="/path/to/models/Qwen2.5-VL-3B-Instruct"
DATASET_TYPE="text-vision"  # For VL model, use text-vision
NSAMPLES=128  # Number of calibration samples
GPU_ID=0  # GPU device ID
DATA_CACHE_DIR="${DATA_CACHE_DIR:-./data_cache}"

echo "========================================="
echo "Generating Activation Scales"
echo "========================================="
echo "Model: ${MODEL_PATH}"
echo "Dataset Type: ${DATASET_TYPE}"
echo "Number of Samples: ${NSAMPLES}"
echo "========================================="

# Create necessary directories
mkdir -p "${DATA_CACHE_DIR}" ./act_scales

# Generate activation scales
CUDA_VISIBLE_DEVICES=${GPU_ID} python generate_act_scale_shift.py \
    --model ${MODEL_PATH} \
    --dataset-type ${DATASET_TYPE} \
    --cache_dir "${DATA_CACHE_DIR}" \
    --nsamples ${NSAMPLES}

echo "========================================="
echo "Activation scales generated successfully!"
echo "Output saved to: ./act_scales/"
echo "========================================="
