# Calibration metadata

These two files are the exact, ordered 128-record calibration subsets used by
the reference Qwen3-VL-8B W4A8 runs:

- `mbq_qig_coco_128.json`: the first 128 records after the source MBQ/QIG
  loader's NumPy `default_rng(seed=42)` shuffle. The unified preparation script
  passes `--no_calib_shuffle` because this exported subset is already ordered.
- `masquant_coco_128.json`: the first 128 records consumed by MASQuant's
  text-vision calibration loader.

Only metadata and text are included. Every `image` value is relative to the
external image root and has the form `coco/train2017/<image-id>.jpg`. Download
COCO 2017 train images using the command in the root README.

SHA256:

```text
e0882db07699e40fe1309c8436ac4c9029aea4e2a8b9269633d6c7f093035c88  mbq_qig_coco_128.json
4cf4757949cb5a18e586fd861c5e8e054fc35d0d1d2d89bc31c205ec2d39e12e  masquant_coco_128.json
```

The JSON files contain image references and text. Download the COCO 2017
train images separately. See `THIRD_PARTY.md` for dataset and code notices.

MQuant uses the first 128 TextVQA_VAL rows for GPTQ and exactly 256 rows at
`floor(i * (N - 1) / 255)` for static activation calibration. Generic ViT
methods select 128 rows at `floor(i * (N - 1) / 127)`. Selection is deterministic;
MQuant and NoisyQuant use algorithm seed 42. The stage ID lists and overlap
counts are in `paper_results/track3/track3_calibration_*`.

`experiments/*.json` contains executable method/model/precision configurations.
Use `python scripts/run_experiment.py --config <file> --dry-run` to inspect a
command. Required paths are expanded from environment variables without a shell.
`compute_workload.json`, `bootstrap_samples.json` and `e2e_samples.jsonl` define
the input workload, statistical inputs and eight-image deployment workload.
