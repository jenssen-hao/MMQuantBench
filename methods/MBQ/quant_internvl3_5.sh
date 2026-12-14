export CUDA_VISIBLE_DEVICES=5
python3 -W ignore main_quant.py \
    --model internvl3_5 \
    --model_args pretrained="/path/to/models/InternVL3_5-14B-Instruct" \
    --calib_data coco \
    --data_path "/path/to/benchmark/methods/MBQ/data/coco/coco.json" \
    --image_folder "/path/to/benchmark/methods/MBQ/data" \
    --n_samples 128 \
    --method mbq \
    --run_process \
    --w_bit 8 \
    --a_bit 8 \
    --reweight \
    --distort \
    --loss_mode mae \
    --scale_path "scale_cache/mbq/internvl3_5_14B_w8a8.pt"
