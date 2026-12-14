export CUDA_VISIBLE_DEVICES=3
python3 -W ignore eval_general.py \
    --model qwen3_vl \
    --model_args pretrained="/path/to/models/Qwen3-VL-32B-Instruct",max_pixels=786432,max_num_frames=32,attn_implementation=flash_attention_2 \
    --tasks activitynetqa \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix qwen3_vl_32B_mbq_w8a8 \
    --output_path "/path/to/benchmark/methods/MBQ/results_qwen3vl_32B_w8a8/activitynetqa" \
    --method mbq \
    --pseudo_quant \
    --w_bit 8 \
    --a_bit 8 \
    --scale_path "/path/to/benchmark/methods/MBQ/scale_cache/mbq/qwen3vl_32B_w8a8.pt"
