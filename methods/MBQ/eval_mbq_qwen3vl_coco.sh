export CUDA_VISIBLE_DEVICES=0
python3 -W ignore eval_general.py \
    --model qwen3_vl \
    --model_args pretrained="/path/to/models/Qwen3-VL-32B-Instruct" \
    --tasks coco_karpathy_test,nocaps_val \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix qwen3_vl_32B_mbq_w8a8 \
    --output_path "/path/to/benchmark/methods/MBQ/results_qwen3vl_32B_w8a8/coco" \
    --method mbq \
    --pseudo_quant \
    --w_bit 8 \
    --a_bit 8 \
    --scale_path "/path/to/benchmark/methods/MBQ/scale_cache/mbq/qwen3vl_32B_w8a8.pt"
