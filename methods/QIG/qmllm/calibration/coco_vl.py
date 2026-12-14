import os, json
import numpy as np
import torch
from PIL import Image
from datasets import load_dataset

from qmllm.calibration.tensor_utils import merge_prompt_batches

def load_image(image_path):
    # Load the image using use PIL, we don't support tcs_loader
    return Image.open(image_path).convert('RGB')


def get_multimodal_calib_dataset(
    data_path,
    image_folder,
    model,
    n_samples=128,
    few_shot_format=False,
    interleave_format=False,
    text_data_path=None,
    shuffle=True,
    micro_bs=16,
):
    # ------------- load dataset -------------
    if data_path.endswith(".jsonl"):
        dataset = []
        with open(data_path, "r") as json_file:
            for line in json_file:
                dataset.append(json.loads(line.strip()))
    elif data_path.endswith(".json"):
        with open(data_path, "r") as json_file:
            dataset = json.load(json_file)
    else:
        raise ValueError(f"Unsupported file type: {data_path}")

    if shuffle:
        rng = np.random.default_rng(seed=42)
        rng.shuffle(dataset)

    # ------------- sanity check -------------
    if few_shot_format and interleave_format:
        raise ValueError("You cannot specify both few_shot_format and interleave_format at the same time!")

    # ------------- build pure_text once (if needed) -------------
    pure_text = None
    if interleave_format:
        from datasets import load_dataset
        if not text_data_path:
            text_ds = load_dataset("mit-han-lab/pile-val-backup", split="validation")
        else:
            text_ds = load_dataset(text_data_path, split="validation")

        if shuffle:
            text_ds = text_ds.shuffle(seed=42)

        samples = []
        n_run = 0
        for item in text_ds:
            line = item["text"].strip()
            ids = model.tokenizer.encode(line)
            if len(ids) > 512:
                samples.append(torch.tensor(ids[:512], dtype=torch.long))
                n_run += 1
            if n_run == 128:
                break
        pure_text = samples

    accumulated = None

    for st in range(0, n_samples, micro_bs):
        micro_data_list = []
        ed = min(st + micro_bs, n_samples)

        for i in range(st, ed):
            idx = i % len(dataset)
            data_item = dataset[idx]

            # load images
            if "image" in data_item and data_item["image"] and len(data_item["image"]) != 0:
                images = []
                if isinstance(data_item["image"], list):
                    for image_path in data_item["image"]:
                        full_image_path = os.path.join(image_folder, image_path)
                        images.append(load_image(full_image_path))
                else:
                    full_image_path = os.path.join(image_folder, data_item["image"])
                    images.append(load_image(full_image_path))
            else:
                images = None

            data_dict = model.preprocess_data(images, data_item)
            micro_data_list.append(data_dict)

        examples = model.data_collator(micro_data_list)

        if few_shot_format:
            examples = model.few_shot_data_samples(examples)

        if interleave_format:
            examples = model.interleave_data_samples(examples, pure_text=pure_text)

        prompt_inputs, prompt_kwargs = model.generate_input(examples)
        accumulated = merge_prompt_batches(accumulated, (prompt_inputs, prompt_kwargs))

        # cleanup
        del micro_data_list, examples, prompt_inputs, prompt_kwargs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return accumulated
