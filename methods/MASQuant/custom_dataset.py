
from datasets import load_dataset
from typing import Dict
import json
import os
import copy


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_VISION_JSON = os.path.join(
    _THIS_DIR, "dataset", "sharegpt4v_instruct_gpt4-vision_cap100k_filtered_coco_image.json"
)
_DEFAULT_IMAGE_ROOT = os.environ.get("MASQUANT_IMAGE_ROOT", "/path/to/calibration-data")


def _resolve_vision_dataset():
    dataset_json = os.environ.get("MASQUANT_VISION_JSON", _DEFAULT_VISION_JSON)
    image_root = os.environ.get("MASQUANT_IMAGE_ROOT", _DEFAULT_IMAGE_ROOT)
    prefix_path = image_root
    if not prefix_path.startswith(("file://", "http://", "https://")):
        prefix_path = "file://" + os.path.abspath(prefix_path)
    return dataset_json, prefix_path.rstrip("/") + "/"

def prepare_dataset(n_sample: int = 8, data_type: str = 'text-vision') -> list[list[dict]]:
    from datasets import load_dataset

    if data_type == 'text-only':
        dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split=f"train[:{n_sample}]")
        return [
            [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
                    ],
                },            
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": sample['text']},
                    ],
                }
            ]
            for sample in dataset
        ]
    elif data_type == 'audio-only':
        dataset_json = os.environ.get(
            "MASQUANT_AUDIO_JSON", "/path/to/audio-dataset.jsonl"
        )
        prefix_path = "file://" + os.environ.get(
            "MASQUANT_AUDIO_ROOT", "/path/to/audio-data"
        )
        conversations = []
        with open(dataset_json, "r") as json_file:
            lines = json_file.readlines()
            for line in lines:
                dataset = json.loads(line)
                prompt = dataset["prompt"]
                for item in prompt:
                    if item["role"] == "user":
                        item["content"] = [entry for entry in item["content"] if entry["type"] != "text"]
                
                conversations.append(prompt)
        return conversations[:n_sample]
    elif data_type == 'vision-only':
        dataset_json, prefix_path = _resolve_vision_dataset()
        with open(dataset_json, "r") as json_file:
            dataset = json.load(json_file)
            
        dataset_ret = []
        for i in range(n_sample):
            data_item = dataset[i]

            conversations = data_item["conversations"]
            for conv in conversations:
                if conv["from"] == "human":
                    user_text = conv["value"]
                    if "<image>" in user_text:
                        user_text = user_text.replace("<image>", "")
                    if "\n" in user_text:
                        user_text = user_text.replace("\n", "")
                if conv["from"] == "gpt":
                    asst_text = conv["value"]
            image_path = data_item["image"]
            item = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": prefix_path + image_path}
                    ]
                }
            ]
            dataset_ret.append(item)

        return dataset_ret
    elif data_type == 'text-audio':
        dataset_json = os.environ.get(
            "MASQUANT_AUDIO_JSON", "/path/to/audio-dataset.jsonl"
        )
        prefix_path = "file://" + os.environ.get(
            "MASQUANT_AUDIO_ROOT", "/path/to/audio-data"
        )
        conversations = []
        with open(dataset_json, "r") as json_file:
            lines = json_file.readlines()
            for line in lines:
                dataset = json.loads(line)
                conversations.append(dataset["prompt"])
        return conversations[:n_sample]
    elif data_type == 'text-vision':
        dataset_json, prefix_path = _resolve_vision_dataset()
        with open(dataset_json, "r") as json_file:
            dataset = json.load(json_file)
            
        dataset_ret = []
        for i in range(n_sample):
            data_item = dataset[i]

            conversations = data_item["conversations"]
            for conv in conversations:
                if conv["from"] == "human":
                    user_text = conv["value"]
                    if "<image>" in user_text:
                        user_text = user_text.replace("<image>", "")
                    if "\n" in user_text:
                        user_text = user_text.replace("\n", "")
                if conv["from"] == "gpt":
                    asst_text = conv["value"]
            image_path = data_item["image"]
            item = [
                # {
                #     "role": "system",
                #     "content": [
                #         {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
                #     ],
                # },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": prefix_path + image_path},
                        {"type": "text", "text": user_text}
                    ],
                }
            ]
            dataset_ret.append(item)

        return dataset_ret
    elif data_type == 'text-audio-vision' or data_type == 'mas_mix_dataset' :
        dataset_json = 'data/jsonls/omnibench.jsonl'
        if data_type == 'mas_mix_dataset':
            dataset_json = 'data/jsonls/mas_mix_dataset.jsonl'        
        conversations = []
        with open(dataset_json, "r") as json_file:
            lines = json_file.readlines()
            for line in lines:
                dataset = json.loads(line)
                conversations.append(dataset["prompt"])
        return conversations[:n_sample]        
    else:
        print(f'data_type: {data_type} is not supported yet.')
        return []


def batched(iterable, n: int, process_func):
    # batched('ABCDEFG', 3) → ABC DEF G
    assert n >= 1, "batch size must be at least one"
    from itertools import islice
    iterator = iter(iterable)
    while batch := tuple(islice(iterator, n)):
        if process_func is None:
            yield batch
        else:
            yield [process_func(item) for item in batch]

def preprocess_dataset(sample: Dict) -> Dict:
    return sample

def _open_image(image_ref):
    from io import BytesIO

    import requests
    from PIL import Image

    if isinstance(image_ref, Image.Image):
        return image_ref.convert("RGB")

    image_ref = str(image_ref)
    if image_ref.startswith("file://"):
        image_ref = image_ref[len("file://"):]
    if image_ref.startswith(("http://", "https://")):
        response = requests.get(image_ref, timeout=30)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    return Image.open(image_ref).convert("RGB")


def _build_internvl_transform(input_size):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio = (1, 1)
    best_ratio_diff = float("inf")
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _dynamic_preprocess_internvl(image, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = _find_closest_aspect_ratio(
        aspect_ratio,
        set(target_ratios),
        orig_width,
        orig_height,
        image_size,
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))

    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def _load_internvl_image(image_ref, input_size=448, max_num=12):
    import torch

    transform = _build_internvl_transform(input_size)
    image = _open_image(image_ref)
    images = _dynamic_preprocess_internvl(
        image,
        image_size=input_size,
        max_num=max_num,
        use_thumbnail=True,
    )
    return torch.stack([transform(img) for img in images])


def _extract_internvl_question_and_images(sample):
    text_parts = []
    image_refs = []
    for message in sample:
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            text_parts.append(content)
            continue
        for item in content:
            item_type = item.get("type")
            if item_type == "image":
                text_parts.append("<image>")
                image_refs.append(item.get("image") or item.get("url") or item.get("path"))
            elif item_type == "text":
                text_parts.append(item.get("text", ""))
    question = "\n".join(part.strip() for part in text_parts if part and part.strip())
    return question, image_refs


def _prepare_internvl_dataset_before_quant(tokenizer, batch, internvl_model, max_num=None, total_max_num=64):
    import torch

    if internvl_model is None:
        raise ValueError("internvl_model is required when is_internvl=True")

    config = internvl_model.config
    image_size = config.force_image_size or config.vision_config.image_size
    max_num = max_num or getattr(config, "max_dynamic_patch", 12)
    img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    internvl_model.img_context_token_id = img_context_token_id

    queries = []
    pixel_values_list = []
    all_num_patches = []
    for sample in batch:
        question, image_refs = _extract_internvl_question_and_images(sample)
        if not image_refs:
            raise ValueError("InternVL calibration currently expects at least one image per sample")

        if "<image>" not in question:
            question = " ".join(["<image>"] * len(image_refs)) + "\n" + question

        image_num = len(image_refs)
        dynamic_max_num = max(1, min(max_num, total_max_num // image_num))
        num_patches_list = []
        for image_ref in image_refs:
            pixel_values = _load_internvl_image(
                image_ref,
                input_size=image_size,
                max_num=dynamic_max_num,
            )
            pixel_values_list.append(pixel_values)
            num_patches_list.append(pixel_values.shape[0])
        all_num_patches.extend(num_patches_list)

        template = copy.deepcopy(internvl_model.conv_template)
        template.system_message = internvl_model.system_message
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        for num_patches in num_patches_list:
            image_tokens = "<img>" + "<IMG_CONTEXT>" * internvl_model.num_image_token * num_patches + "</img>"
            query = query.replace("<image>", image_tokens, 1)
        queries.append(query)

    pixel_values = torch.cat(pixel_values_list, dim=0).to(torch.bfloat16)
    image_flags = torch.ones(pixel_values.shape[0], 1, dtype=torch.long)
    tokenizer.padding_side = "left"
    model_inputs = tokenizer(queries, return_tensors="pt", padding=True)
    return {
        "pixel_values": pixel_values,
        "input_ids": model_inputs["input_ids"],
        "attention_mask": model_inputs["attention_mask"],
        "image_flags": image_flags,
    }


def prepare_dataset_before_quant(processor, calibration_dataset, batch_size: int = 1, is_qwen_vl: bool = False, is_minicpm: bool = False, is_qwen3_vl: bool = False, is_internvl: bool = False, internvl_model=None):
    import torch
    from PIL import Image
    import requests
    from io import BytesIO
    
    calib_data = []
    for batch in batched(calibration_dataset, batch_size, process_func=preprocess_dataset):
        if is_internvl:
            inputs = _prepare_internvl_dataset_before_quant(processor, batch, internvl_model)
            calib_data.append(inputs)
        elif is_minicpm:
            # For MiniCPM-V, we need both image and text to compute proper activation scales
            # We'll process the full multimodal input
            try:
                inputs = processor(batch, return_tensors="pt", max_slice_nums=9)
                calib_data.append(inputs)
            except Exception as e:
                print(f"Error processing MiniCPM input: {e}")
                import traceback
                traceback.print_exc()
                continue
        elif is_qwen3_vl or is_qwen_vl:
            from qwen_vl_utils import process_vision_info
            texts = processor.apply_chat_template(batch, tokenize=False, add_generation_prompt=True)
            if isinstance(texts, str):
                texts = [texts]
            image_inputs, video_inputs = process_vision_info(batch)
            inputs = processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            calib_data.append(inputs)
        else:
            from qwen_omni_utils import process_mm_info
            text = processor.apply_chat_template(batch, tokenize=False, add_generation_prompt=True)
            audios, images, videos = process_mm_info(batch, use_audio_in_video=False)
            inputs = processor(text=text, images=images, videos=videos, audio=audios, padding=True, return_tensors="pt")
            calib_data.append(inputs)
    return calib_data
