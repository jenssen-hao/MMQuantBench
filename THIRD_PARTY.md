# Third-party notices

MMQuantBench includes source adaptations for model support, calibration,
evaluation, component experiments and deployment. Each component retains its
upstream copyright and license.

- `model-eval/`: [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval),
  version 0.7.1 with local adapters; MIT and Apache-2.0 components.
  License: `model-eval/LICENSE`.
- `methods/MBQ/`: [MBQ](https://github.com/thu-nics/MBQ), base revision
  `a4d460dfb4b1c07b5d1f3ddda6e86d1c90d6e7f1`; MIT.
  License: `methods/MBQ/LICENSE`.
- `methods/QIG/`: [QIG](https://github.com/ucas-xiang/QIG), base revision
  `06fa88134671647827dea08dc37c50c81e4eeac7`; MIT.
  License: `methods/QIG/LICENSE`.
- `methods/MASQuant/`: [EfficientAI/masquant](https://github.com/alibaba/EfficientAI/tree/main/masquant),
  local model adaptations; Apache-2.0. License: `methods/MASQuant/LICENSE`.
- `methods/MASQuant/lm_eval/`: adaptations of
  [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness),
  MIT, Copyright (c) 2020 EleutherAI. License: its own `LICENSE.md`, retained
  from upstream v0.3.0.
- `methods/MQuant/`: [MQuant](https://github.com/StiphyJay/MQuant), base revision
  `7b3e8196e6930b5ce16ec3f058e46687b5d59a6d`. The upstream README declares
  MIT; its source snapshot does not supply the linked license text.
  The declaration is retained in `licenses/MQuant-upstream-notice.txt`.
- `methods/MQuant/third/VLMEvalKit/`: [VLMEvalKit](https://github.com/open-compass/VLMEvalKit),
  Apache-2.0. License: its own `LICENSE`.
- The `blip2_instruct_vicuna7b.yaml` and `blip2_instruct_vicuna13b.yaml`
  files under `methods/MQuant/third/VLMEvalKit/vlmeval/vlm/misc/` retain the
  [LAVIS](https://github.com/salesforce/LAVIS) BSD-3-Clause license,
  Copyright (c) 2022 Salesforce, Inc. License: `licenses/LAVIS.txt`.
- Legacy Qwen-VL files in `methods/MQuant/model/` (`configuration_qwen.py`,
  `modeling_qwen.py`, `modeling_qwen_opt.py`, `qwen_generation_utils.py`,
  `tokenization_qwen.py`, `visual.py`, `visual_opt.py`) and
  `model-eval/lmms_eval/models/model_utils/qwen/qwen_generate_utils.py`
  contain [Qwen-VL](https://github.com/QwenLM/Qwen-VL) source/adaptations,
  Copyright (c) Alibaba Cloud. These portions retain the Tongyi Qianwen
  LICENSE AGREEMENT in `licenses/Qwen-VL.txt` and the attribution in `NOTICE`.
  This notice concerns the bundled legacy source; downloaded model weights
  retain the terms of their respective model releases.
- `methods/MQuant/plugin/modeling_chatglm.py`: GLM-4 model source/adaptations;
  Apache-2.0. License: `licenses/GLM-4.txt`, retained from the
  [2024 source release](https://github.com/THUDM/GLM-4/blob/c0a6d1e0fa744ebc47d5245aa479cb9e455f2976/LICENSE).
  Its rotary-embedding implementation cites
  [labml](https://github.com/labmlai/annotated_deep_learning_paper_implementations);
  the MIT notice, Copyright (c) 2020 Varuna Jayasiri, is in `licenses/labml.txt`.
- `methods/MQuant/vision_quant/gptq/`: [GPTQ](https://github.com/IST-DASLab/gptq),
  Apache-2.0. License: its own `LICENSE`.
- `methods/MQuant/vision_quant/noisyquant.py`: Qwen3-VL adaptation of
  [NoisyQuant](https://github.com/kriskrisliu/NoisyQuant); MIT.
  License: `methods/MQuant/vision_quant/LICENSE-NoisyQuant`.
- `methods/MQuant/vision_quant/smoothquant.py`: Qwen3-VL adaptation of
  [SmoothQuant](https://github.com/mit-han-lab/smoothquant); MIT.
  License: `methods/MQuant/vision_quant/LICENSE-SmoothQuant`.
- `scripts/score_captions.py`: feature extraction and normalization adapted
  from [CLIPScore](https://github.com/jmhessel/clipscore), Jack Hessel et al.,
  MIT. License: `licenses/CLIPScore.txt`.

CUTLASS v4.2.1, the pinned QQQ source and OpenAI CLIP are external dependencies.
See `deployment/operator/THIRD_PARTY.md` for kernel provenance and setup.
Model checkpoints and dataset images/videos are downloaded separately under
their respective terms.

## Calibration data

`configs/mbq_qig_coco_128.json` and `configs/masquant_coco_128.json` contain
selected ShareGPT4V conversation/caption text and COCO image references.
ShareGPT4V is distributed under CC BY-NC 4.0 and its stated research-use
restrictions. Attribution, source, selection changes and upstream terms are
retained in `licenses/ShareGPT4V-NOTICE.txt`; the full CC license is in
`licenses/CC-BY-NC-4.0.txt`. COCO images are not bundled and retain their
individual image licenses. The repository's Apache-2.0 license does not
relicense these calibration texts.

The compact sample files in `paper_results/track3/samples/` contain sample
identifiers, evaluation scores and model predictions for paired bootstrap
analysis. Model weights and the original evaluation images, videos and full
question/answer datasets are obtained separately.
