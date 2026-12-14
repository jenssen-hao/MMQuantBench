# tasks里目前我去掉了mmbench_en_dev以测试
export CUDA_VISIBLE_DEVICES=4
python3 -W ignore eval_general.py \
    --model internvl3_5 \
    --model_args pretrained="/path/to/models/InternVL3_5-14B-Instruct" \
    --tasks gqa,textvqa_val,docvqa_val,chartqa,mme,mmbench_en_dev \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix internvl3_5_14B_mbq_w8a8 \
    --output_path "/path/to/benchmark/methods/MBQ/results_internvl3_5_14B_w8a8/image" \
    --method mbq \
    --pseudo_quant \
    --w_bit 8 \
    --a_bit 8 \
    --scale_path "/path/to/benchmark/methods/MBQ/scale_cache/mbq/internvl3_5_14B_w8a8.pt"
