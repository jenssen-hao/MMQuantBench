accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=12845056,max_num_frames=64,attn_implementation=flash_attention_2 \
    --tasks gqa \
    --batch_size 1 \
