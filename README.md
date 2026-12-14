# MMQuantBench

**MMQuantBench: Benchmarking Quantization Performance and Deployment Efficiency in Multimodal Large Language Models**

Official implementation of MMQuantBench, **accepted at AAAI 2027**.

MMQuantBench evaluates post-training quantization for multimodal large language
models across multimodal capabilities, bit widths, model components, model
scales, and practical deployment efficiency. It provides calibration,
evaluation, and deployment code for a BF16 baseline and four quantization
methods: **MBQ, QIG, MASQuant, and MQuant**.

- **Model families:** Qwen3-VL (4B, 8B, 32B) and InternVL3.5 (4B, 8B, 14B).
- **Precisions:** W8A8 and W4A8.
- **Tasks:** 11 image-understanding, image-captioning, and video-understanding
  datasets.
- **Deployment:** W8A8/W4A8 operator benchmarks and Qwen3-VL-8B W8A8
  end-to-end inference.

## 1. Repository structure

```text
MMQuantBench/
├── README.md
├── LICENSE
├── NOTICE
├── THIRD_PARTY.md
├── CITATION.cff
├── requirements.txt
├── configs/                       # Calibration samples, tasks, experiment configurations
├── scripts/                       # Unified calibration, evaluation, and analysis entry points
├── model-eval/                    # BF16 baseline and shared evaluation framework
├── methods/
│   ├── MBQ/
│   ├── QIG/
│   ├── MASQuant/
│   └── MQuant/
├── deployment/
│   ├── operator/                  # Operator benchmarks and quantization backends
│   └── e2e/                       # Full-model deployment and timing
├── paper_results/                 # Paper results, sample statistics, reference measurements
├── licenses/                      # Third-party licenses and data attribution
├── docs/
│   └── ENVIRONMENT.md
└── tests/
```

Download model weights and datasets separately, and generate the quantization
artifacts using the commands below. Keep these large assets outside the source
checkout.

## 2. Shared environment

Calibration, evaluation, caption scoring, operator benchmarks, and end-to-end
deployment use one environment. The recommended stack is Linux, Python 3.10,
PyTorch 2.5.1, CUDA 12.4, and Transformers 4.57.0.

```bash
git clone https://github.com/jenssen-hao/MMQuantBench.git
cd MMQuantBench

conda create -n mmquantbench python=3.10 -y
conda activate mmquantbench

python -m pip install --upgrade pip setuptools wheel
python -m pip install \
  torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

For evaluation with FlashAttention, install its extension in the same environment:

```bash
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

The unified evaluation entry points also support `--attention sdpa`. Use the
same attention implementation throughout an accuracy comparison. The end-to-end
deployment scripts use SDPA.

```bash
python - <<'PY'
import torch
import transformers

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Transformers:", transformers.__version__)
print("GPU count:", torch.cuda.device_count())
assert torch.cuda.is_available()
PY
```

MBQ and QIG each retain their own implementation of the `qmllm` package. The
unified runners start separate processes and select the corresponding source
with `PYTHONPATH`, while sharing the Conda environment. **Do not install MBQ
or QIG with `pip install -e`.**

See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for additional environment details.

## 3. Model and data paths

The examples below use **Qwen3-VL-8B-Instruct at W4A8**. Run all commands from
the repository root.

```bash
export MODEL_ROOT=/path/to/models
export DATA_ROOT=/path/to/datasets
export ARTIFACT_ROOT=/path/to/quantization-artifacts
export OUTPUT_ROOT=/path/to/results

export MODEL_PATH="$MODEL_ROOT/Qwen3-VL-8B-Instruct"
export MODEL_TAG=qwen3vl8b
export MODEL_BACKEND=qwen3_vl

export GPU_IDS=0
export ATTENTION=flash_attention_2
export IMAGE_ARGS=max_pixels=1605632

export HF_HOME="$DATA_ROOT/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export LMUData="$DATA_ROOT/LMUData"

mkdir -p "$MODEL_ROOT" "$DATA_ROOT" "$ARTIFACT_ROOT" \
  "$OUTPUT_ROOT" "$LMUData"

hf download Qwen/Qwen3-VL-8B-Instruct --local-dir "$MODEL_PATH"
```

Authenticate with `hf auth login` when a dataset or model requires access.
Calibration and evaluation accept a comma-separated GPU list, such as
`--gpu 0,1`, and use `device_map=auto` within that visible set.

## 4. Calibration data

MBQ and QIG use the 128 records in `configs/mbq_qig_coco_128.json`. MASQuant
uses the 128 records in `configs/masquant_coco_128.json`. These JSON files
include the calibration text and relative image paths. Download the COCO
train2017 images separately:

```bash
export CALIB_JSON="$PWD/configs/mbq_qig_coco_128.json"
export MAS_CALIB_JSON="$PWD/configs/masquant_coco_128.json"
export CALIB_IMAGE_ROOT="$DATA_ROOT/calibration-images"

mkdir -p "$CALIB_IMAGE_ROOT/coco"
curl -L --fail --retry 3 \
  http://images.cocodataset.org/zips/train2017.zip \
  -o "$CALIB_IMAGE_ROOT/train2017.zip"
unzip -q "$CALIB_IMAGE_ROOT/train2017.zip" \
  -d "$CALIB_IMAGE_ROOT/coco"
```

The image layout is:

```text
$CALIB_IMAGE_ROOT/
└── coco/
    └── train2017/
        ├── 000000000009.jpg
        └── ...
```

MQuant uses `TextVQA_VAL`: the first 128 records for GPTQ and 256 records
selected at evenly spaced positions for static activation calibration. The
evaluator obtains the TSV automatically; it can also be downloaded in advance:

```bash
curl -L --fail --retry 3 \
  https://opencompass.openxlab.space/utils/VLMEval/TextVQA_VAL.tsv \
  -o "$LMUData/TextVQA_VAL.tsv"
```

The calibration JSON texts retain the ShareGPT4V terms described in
[Section 13](#13-licenses-and-citation).

## 5. Generate quantization parameters

Set the precision and artifact filenames:

```bash
export W_BITS=4
export A_BITS=8
export PRECISION="w${W_BITS}a${A_BITS}"

export MBQ_SCALE="$ARTIFACT_ROOT/${MODEL_TAG}-${PRECISION}-mbq.pt"
export QIG_SCALE="$ARTIFACT_ROOT/${MODEL_TAG}-${PRECISION}-qig-g128.pt"
export MAS_ACT_SCALE="$ARTIFACT_ROOT/${MODEL_TAG}-${PRECISION}-mas-act.pt"
export MAS_PARAMS="$ARTIFACT_ROOT/${MODEL_TAG}-${PRECISION}-mas-params.pth"
```

### MBQ

```bash
python scripts/prepare_quantization.py \
  --method mbq --model "$MODEL_BACKEND" \
  --model-path "$MODEL_PATH" \
  --calibration-json "$CALIB_JSON" \
  --image-root "$CALIB_IMAGE_ROOT" \
  --output "$MBQ_SCALE" \
  --w-bits "$W_BITS" --a-bits "$A_BITS" --samples 128 \
  --attention "$ATTENTION" --gpu "$GPU_IDS"
```

### QIG

```bash
python scripts/prepare_quantization.py \
  --method qig --model "$MODEL_BACKEND" \
  --model-path "$MODEL_PATH" \
  --calibration-json "$CALIB_JSON" \
  --image-root "$CALIB_IMAGE_ROOT" \
  --output "$QIG_SCALE" \
  --w-bits "$W_BITS" --a-bits "$A_BITS" --samples 128 \
  --qig-group-size 128 --qig-micro-batch-size 1 \
  --attention "$ATTENTION" --gpu "$GPU_IDS"
```

### MASQuant

```bash
python scripts/prepare_quantization.py \
  --method masquant --model "$MODEL_BACKEND" \
  --model-path "$MODEL_PATH" \
  --calibration-json "$MAS_CALIB_JSON" \
  --image-root "$CALIB_IMAGE_ROOT" \
  --act-scales "$MAS_ACT_SCALE" \
  --output "$MAS_PARAMS" \
  --cache-dir "$DATA_ROOT/masquant-cache" \
  --w-bits "$W_BITS" --a-bits "$A_BITS" \
  --samples 128 --epochs 2 \
  --attention "$ATTENTION" --gpu "$GPU_IDS"
```

The MASQuant command collects modality-specific activation statistics and then
optimizes LET parameters. It produces an activation-scale file and a learned
parameter file. To regenerate an existing activation-scale file, add `--force`.

MQuant performs GPTQ and static activation calibration through the evaluation
entry point. Use `--dump-static` to save the calibrated model, as shown below.

To generate **W8A8** artifacts, set `W_BITS=8`, rerun the artifact filename
exports above, and rerun the three preparation commands. Generate separate
artifacts for each model checkpoint, precision, and quantization method.

## 6. Accuracy evaluation

Set the image-understanding tasks:

```bash
export TASKS=gqa,textvqa_val,docvqa_val,chartqa,mme,mmbench_en_dev
```

### BF16 baseline

```bash
python scripts/run_benchmark.py \
  --method model-eval --model "$MODEL_BACKEND" \
  --model-path "$MODEL_PATH" \
  --tasks "$TASKS" --model-args-extra "$IMAGE_ARGS" \
  --output-dir "$OUTPUT_ROOT/${MODEL_TAG}-bf16" \
  --attention "$ATTENTION" --gpu "$GPU_IDS"
```

### MBQ

```bash
python scripts/run_benchmark.py \
  --method mbq --model "$MODEL_BACKEND" \
  --model-path "$MODEL_PATH" --scale-path "$MBQ_SCALE" \
  --w-bits "$W_BITS" --a-bits "$A_BITS" \
  --tasks "$TASKS" --model-args-extra "$IMAGE_ARGS" \
  --output-dir "$OUTPUT_ROOT/${MODEL_TAG}-mbq-${PRECISION}" \
  --attention "$ATTENTION" --gpu "$GPU_IDS"
```

### QIG

```bash
python scripts/run_benchmark.py \
  --method qig --model "$MODEL_BACKEND" \
  --model-path "$MODEL_PATH" --scale-path "$QIG_SCALE" \
  --qig-group-size 128 \
  --w-bits "$W_BITS" --a-bits "$A_BITS" \
  --tasks "$TASKS" --model-args-extra "$IMAGE_ARGS" \
  --output-dir "$OUTPUT_ROOT/${MODEL_TAG}-qig-${PRECISION}" \
  --attention "$ATTENTION" --gpu "$GPU_IDS"
```

### MASQuant

```bash
python scripts/run_benchmark.py \
  --method masquant --model "$MODEL_BACKEND" \
  --model-path "$MODEL_PATH" --mas-params "$MAS_PARAMS" \
  --w-bits "$W_BITS" --a-bits "$A_BITS" \
  --tasks "$TASKS" --model-args-extra "$IMAGE_ARGS" \
  --output-dir "$OUTPUT_ROOT/${MODEL_TAG}-masquant-${PRECISION}" \
  --attention "$ATTENTION" --gpu "$GPU_IDS"
```

### MQuant

```bash
python scripts/run_benchmark.py \
  --method mquant --model "$MODEL_BACKEND" \
  --model-path "$MODEL_PATH" \
  --w-bits "$W_BITS" --a-bits "$A_BITS" \
  --visual-w-bits 16 --visual-a-bits 16 \
  --calibration-samples 128 --calib-num 256 \
  --dump-static "$ARTIFACT_ROOT/${MODEL_TAG}-${PRECISION}-mquant-static.pt" \
  --tasks "$TASKS" --model-args-extra "$IMAGE_ARGS" \
  --output-dir "$OUTPUT_ROOT/${MODEL_TAG}-mquant-${PRECISION}" \
  --attention "$ATTENTION" --gpu "$GPU_IDS"
```

Add `--calibrate-only` to generate only the MQuant calibrated model.

For a quick evaluation check, use `--tasks textvqa_val --limit 1`. Results and
sample predictions are written under `--output-dir`. Add `--dry-run` to inspect
the expanded command.

The `configs/experiments/` directory also provides method, model-family, and
precision configurations:

```bash
python scripts/run_experiment.py \
  --config configs/experiments/qwen3_vl_mquant_w4.json \
  --task-set image
```

## 7. Captioning, video, and InternVL3.5

Captioning task identifiers:

```text
coco_karpathy_test,nocaps_val
```

Video task identifiers:

```text
activitynetqa,mvbench,videomme
```

For Qwen3-VL, image understanding and captioning use
`--model-args-extra max_pixels=1605632`. Video evaluation uses:

```bash
--model-args-extra max_pixels=786432,max_num_frames=32
```

The shared video reader adjusts the sampled frame count to the available even
frame count for short clips: a 31-frame video is sampled at 30 frames. This
handling applies to BF16 and all four quantization methods.

Task presets are available through the experiment runner:

```bash
python scripts/run_experiment.py \
  --config configs/experiments/qwen3_vl_mquant_w4.json \
  --task-set video
```

To use InternVL3.5, download the corresponding checkpoint and update the paths
and model backend:

```bash
export MODEL_PATH="$MODEL_ROOT/InternVL3_5-8B"
export MODEL_TAG=internvl35_8b
export MODEL_BACKEND=internvl3_5
export IMAGE_ARGS=modality=image

hf download OpenGVLab/InternVL3_5-8B --local-dir "$MODEL_PATH"
```

Regenerate the quantization artifacts for that model. InternVL3.5 video
execution uses:

```bash
--model-args-extra modality=video,num_frame=32
```

### Caption metrics and CLIPScore

COCO/NoCaps reference caption metrics require Java. After caption generation,
convert the prediction submission to a filename-to-caption mapping and score it:

```bash
python scripts/convert_lmms_eval_generate_to_clipscore.py \
  --input_json /path/to/coco_captions_val2014_alg_results.json \
  --output_json /path/to/coco_output.json \
  --image_dir /path/to/coco-images

python scripts/score_captions.py \
  --captions /path/to/coco_output.json \
  --image-dir /path/to/coco-images \
  --output /path/to/coco_clipscore.json
```

For NoCaps, convert its `nocaps_val_Bleu_1_scores.json` submission using the
NoCaps image directory, then run the same scoring script. Use the same CLIP
model and image export for all methods.

### ActivityNet-QA scoring

ActivityNet-QA uses `gpt-4o-2024-11-20` for scoring. Set `OPENAI_API_KEY` before
running the task. Requests and responses are cached. To resume scoring saved
predictions:

```bash
python scripts/score_activitynetqa.py \
  --input /path/to/activitynetqa-samples.jsonl \
  --cache "$OUTPUT_ROOT/activitynetqa-judge-cache" \
  --output "$OUTPUT_ROOT/activitynetqa-scores.json"
```

## 8. Track 3: component quantization

Component experiments compare BF16, ViT-only, LLM-only, and joint ViT-LLM
quantization on Qwen3-VL-8B. Supported visual quantizers are GPTQ, SmoothQuant,
NoisyQuant, and MQuant.

For example, quantize the ViT with GPTQ and the LLM with MQuant:

```bash
export MODEL_PATH="$MODEL_ROOT/Qwen3-VL-8B-Instruct"

python scripts/run_benchmark.py \
  --method mquant --model qwen3_vl \
  --model-path "$MODEL_PATH" \
  --w-bits 4 --a-bits 8 \
  --vit-method gptq --visual-w-bits 4 --visual-a-bits 8 \
  --calibration-dataset TextVQA_VAL \
  --calibration-samples 128 --calib-num 256 \
  --tasks textvqa_val,chartqa,mmbench_en_dev,gqa,mme,videomme \
  --model-args-extra max_pixels=1605632 \
  --output-dir "$OUTPUT_ROOT/track3-gptq-mquant-w4a8" \
  --attention "$ATTENTION" --gpu "$GPU_IDS"
```

This component path calibrates the ViT before calibrating the LLM. For ViT-only
quantization, use `--method model-eval` and retain the visual quantization
arguments. Additional combinations, including GPTQ ViT with native MBQ/QIG
LLM quantization, are provided in `configs/experiments/track3_*.json`.

## 9. Operator benchmarks

Operator benchmarks use the shared environment and additionally require CUDA
Toolkit, CUTLASS, and QQQ:

```bash
git clone --branch v4.2.1 \
  https://github.com/NVIDIA/cutlass.git /path/to/cutlass

git clone https://github.com/HandH1998/QQQ.git /path/to/QQQ
git -C /path/to/QQQ checkout \
  54c5c99037200f3b42b94877dcc932989e458409

export CUTLASS_PATH=/path/to/cutlass
export QQQ_PATH=/path/to/QQQ
export CUDA_HOME=/path/to/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.0
```

The architecture value `8.0` corresponds to the A800 used in the paper. CUDA
extensions compile on first use.

Run a small benchmark of Qwen3-VL-8B O Projection at two input lengths:

```bash
python -m deployment.operator.benchmark_all \
  --layer o8b --m 1 128 \
  --targets bf16 cutlass_w8a8 mbq_qig masquant masquant_cmc mquant \
    triton_w4a8 triton_w8a8 \
    mbq_qig_w4a8_qqq masquant_w4a8_qqq \
    masquant_cmc_w4a8_qqq mquant_w4a8_qqq \
  --warmup 2 --iters 3 \
  --cooldown-ms 0 --min-warmup-ms 0 \
  --cmc-pair-repeats 1 \
  --device cuda:0 --skip-clock-check \
  --csv "$OUTPUT_ROOT/operator-smoke.csv"
```

See [deployment/operator/README.md](deployment/operator/README.md) for all model
shapes, input lengths, correctness checks, and the complete A800 timing protocol.

## 10. Generate end-to-end quantization checkpoints

End-to-end deployment uses **Qwen3-VL-8B-Instruct at W8A8** and compares six
paths: BF16, MBQ, QIG, MQuant, MASQuant-Split, and MASQuant-CMC.

First generate Qwen3-VL-8B **W8A8** artifacts using Section 5. Then set:

```bash
export MODEL_PATH="$MODEL_ROOT/Qwen3-VL-8B-Instruct"
export MBQ_W8_SCALE="$ARTIFACT_ROOT/qwen3vl8b-w8a8-mbq.pt"
export QIG_W8_SCALE="$ARTIFACT_ROOT/qwen3vl8b-w8a8-qig-g128.pt"
export MAS_W8_ACT_SCALE="$ARTIFACT_ROOT/qwen3vl8b-w8a8-mas-act.pt"
export MAS_W8_PARAMS="$ARTIFACT_ROOT/qwen3vl8b-w8a8-mas-params.pth"
```

Preparation uses physical GPU 0. The signed MQuant exporter requires that GPU
to be idle and checks the A800 1095 MHz SM clock setting. On a dedicated A800,
configure the clock before preparation:

```bash
sudo nvidia-smi -i 0 -lgc 1095,1095
```

Run the unified preparation command:

```bash
python scripts/run_e2e.py --stage prepare \
  --model "$MODEL_PATH" \
  --image-root "$CALIB_IMAGE_ROOT" \
  --checkpoint-dir "$ARTIFACT_ROOT/e2e/checkpoints" \
  --calibration-dir "$ARTIFACT_ROOT/e2e/calibration" \
  --mbq-scale "$MBQ_W8_SCALE" \
  --qig-scale "$QIG_W8_SCALE" \
  --mas-params "$MAS_W8_PARAMS" \
  --mas-act-scales "$MAS_W8_ACT_SCALE"
```

The command packs MBQ/QIG weights, exports MASQuant-Split, calibrates and packs
MASQuant-CMC, and calibrates and exports the signed MQuant GPTQ checkpoint.
It creates:

```text
qwen3vl8b_mbq_cutlass_affine_w8a8_v3.pt
qwen3vl8b_qig_cutlass_affine_w8a8_v3.pt
qwen3vl8b_masquant_split_w8a8_v1.pt
qwen3vl8b_masquant_cmc_w8a8_v1.pt
qwen3vl8b_mquant_signed_gptq_w8a8_v2.pt
```

To reuse an existing MQuant W8A8 static model, append
`--mquant-static /path/to/mquant-w8a8-static.pt`. Use fresh preparation output
directories. Restore the default GPU clock policy after the preparation or
timing session with `sudo nvidia-smi -i 0 -rgc`.

## 11. End-to-end execution and timing

Run a quick check of all six deployment paths:

```bash
python scripts/run_e2e.py --stage run \
  --model "$MODEL_PATH" \
  --image-root "$CALIB_IMAGE_ROOT" \
  --checkpoint-dir "$ARTIFACT_ROOT/e2e/checkpoints" \
  --mbq-scale "$MBQ_W8_SCALE" \
  --qig-scale "$QIG_W8_SCALE" \
  --smoke-test --gpu 0 \
  --samples 1 --repeats 1 \
  --output-dir "$OUTPUT_ROOT/e2e-smoke"
```

Here `--gpu` selects the physical GPU index. Use a new output directory.
The smoke mode loads one model per subprocess and validates real image
generation, quantized operator dispatch, CUDA Graph replay, and KV caches.
It writes `runs.jsonl` and `results.json`. Use `--samples 8` to check all eight
fixed test images.

Aggregate the measurements:

```bash
python -m deployment.e2e.report_signed_unified \
  --runs "$OUTPUT_ROOT/e2e-smoke/runs.jsonl" \
  --output "$OUTPUT_ROOT/e2e-smoke/summary.csv"
```

The formal paper protocol uses an idle physical A800 GPU 0 at 1095 MHz SM
clock, eight fixed images, and three repetitions, with all six models resident
during measurement. Set the clock with `sudo nvidia-smi -i 0 -lgc 1095,1095`,
then run:

```bash
python scripts/run_e2e.py --stage run \
  --model "$MODEL_PATH" \
  --image-root "$CALIB_IMAGE_ROOT" \
  --checkpoint-dir "$ARTIFACT_ROOT/e2e/checkpoints" \
  --mbq-scale "$MBQ_W8_SCALE" \
  --qig-scale "$QIG_W8_SCALE" \
  --samples 8 --repeats 3 \
  --output-dir "$OUTPUT_ROOT/e2e-formal"
```

Restore the default clock policy with `sudo nvidia-smi -i 0 -rgc` after timing.
The same report command aggregates the formal `runs.jsonl`.

## 12. Paper results and statistical analysis

`paper_results/source_tables/` contains the result workbooks. Other subfolders
provide aggregated results, sample statistics, and deployment measurements.

Recompute Tracks 1, 2, and 4:

```bash
python scripts/aggregate_track12.py \
  --source-dir paper_results/source_tables \
  --output-dir "$OUTPUT_ROOT/track12"
```

Recompute Track 3:

```bash
python scripts/aggregate_track3.py \
  --source-dir paper_results/source_tables/track3 \
  --output-dir "$OUTPUT_ROOT/track3"
```

Run paired bootstrap analysis:

```bash
python scripts/paired_bootstrap.py \
  --manifest configs/bootstrap_samples.json \
  --replicates 10000 --seed 20261028 \
  --output-prefix "$OUTPUT_ROOT/bootstrap/track3"
```

Recompute the operator medians:

```bash
python -m deployment.operator.scripts.summarize \
  deployment/operator/data/run_1.csv \
  deployment/operator/data/run_2.csv \
  deployment/operator/data/run_3.csv \
  --output "$OUTPUT_ROOT/track5-median.csv"
```

Run the release checks:

```bash
python -m unittest discover -s tests -v
```

## 13. Licenses and citation

Original MMQuantBench benchmark scripts and runtime integration are licensed
under [Apache-2.0](LICENSE). Third-party source retains its respective
copyright and license; see [THIRD_PARTY.md](THIRD_PARTY.md), [NOTICE](NOTICE),
and the component license files.

The ShareGPT4V text in the two calibration JSONs is subject to CC BY-NC 4.0
and the upstream research-use terms. See
[licenses/ShareGPT4V-NOTICE.txt](licenses/ShareGPT4V-NOTICE.txt).
Downloaded models and datasets retain their respective release terms.

If you use MMQuantBench, please cite:

```bibtex
@inproceedings{jin2027mmquantbench,
  title     = {MMQuantBench: Benchmarking Quantization Performance
               and Deployment Efficiency in Multimodal Large Language Models},
  author    = {Jin, Shenghao and Ding, Yifu and Yan, Jin and
               Zhang, Renpeng and Du, Jinyang and Wang, Zining and
               Zheng, Xingyu and Guo, Jinyang and Liu, Xianglong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
