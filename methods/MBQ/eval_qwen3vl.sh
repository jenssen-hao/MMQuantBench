export CUDA_VISIBLE_DEVICES=0
python3 -W ignore main.py \
    --model qwen3_vl \
    --model_args pretrained="/path/to/models/Qwen3-VL-8B-Instruct" \
    --tasks textvqa,gqa,mmbench,mme \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix mmmu \
    --method mbq \
    --pseudo_quant \
    --w_bit 4 \
    --a_bit 8 \
    --output_path "/path/to/benchmark/methods/MBQ/results" \
    --scale_path "scale_cache/mbq/qwen3vl_w4a8.pt"