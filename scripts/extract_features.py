#!/usr/bin/env python3
"""
提取二分类评估样本的高维特征，用于后续 t-SNE / UMAP 可视化。

默认提取“最后一个 prompt token 在最后一层 hidden state 中的表示”，
也就是模型生成第一个答案 token（通常是“是/否”）之前的表征。

推荐用于以下 3 个代表性配置：
1) 全模态无文本:
   model_path=/root/autodl-tmp/Qwen-VL-Series-Finetune/output/output_modality_ablation/FFA_OCT_Optos_no_text/uveitis_lora
   data_path=/root/autodl-tmp/dataset/final_模态消融/FFA_OCT_Optos/test_patient_split.json

2) 全模态+文本（基准）:
   model_path=/root/autodl-tmp/Qwen-VL-Series-Finetune/output/output_with_eye_info/uveitis_lora_with_accuracy
   data_path=/root/autodl-tmp/dataset/final_new/test_patient_split.json

3) FFA+OCT+文本（最佳双模态）:
   model_path=/root/autodl-tmp/Qwen-VL-Series-Finetune/output/output_modality_ablation/FFA_OCT/uveitis_lora
   data_path=/root/autodl-tmp/dataset/final_模态消融/FFA_OCT/test_patient_split.json
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor

from src.constants import IGNORE_INDEX
from src.dataset.sft_dataset import DataCollatorForSupervisedDataset, SupervisedDataset
from src.params import DataArguments
from src.utils import get_model_name_from_path, load_pretrained_model


def normalize_answer(text: str) -> str:
    text = (text or "").strip().lower()
    if text in ["是", "是的", "yes", "1", "true", "阳性", "有"]:
        return "是"
    if text in ["否", "不是", "no", "0", "false", "阴性", "无"]:
        return "否"
    if "是" in text and "否" not in text:
        return "是"
    if "否" in text:
        return "否"
    return text


def infer_input_device(model: torch.nn.Module, preferred: str) -> torch.device:
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    try:
        return torch.device(preferred)
    except Exception:
        return torch.device("cpu")


def extract_prompt_and_reference(input_ids: torch.Tensor, labels: torch.Tensor, tokenizer) -> tuple[torch.Tensor, str]:
    label_mask = labels != IGNORE_INDEX
    if label_mask.any():
        answer_start_idx = label_mask.nonzero(as_tuple=True)[0][0].item()
    else:
        answer_start_idx = len(input_ids)

    prompt_ids = input_ids[:answer_start_idx]
    answer_ids = labels[label_mask]
    reference_text = tokenizer.decode(answer_ids, skip_special_tokens=True)
    return prompt_ids, reference_text


def prepare_generation_inputs(
    batch_prompt_ids: list[torch.Tensor],
    original_inputs: dict,
    tokenizer,
    device,
) -> dict:
    batch_size = len(batch_prompt_ids)
    max_prompt_len = max(p.shape[0] for p in batch_prompt_ids) if batch_prompt_ids else 0

    padded_prompts = torch.full(
        (batch_size, max_prompt_len),
        tokenizer.pad_token_id,
        dtype=batch_prompt_ids[0].dtype,
        device=device,
    )
    attention_masks = torch.zeros((batch_size, max_prompt_len), dtype=torch.long, device=device)

    for i, prompt in enumerate(batch_prompt_ids):
        prompt_len = len(prompt)
        padded_prompts[i, :prompt_len] = prompt
        attention_masks[i, :prompt_len] = 1

    model_inputs = {"input_ids": padded_prompts, "attention_mask": attention_masks}

    for key in [
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
        "second_per_grid_ts",
    ]:
        if key in original_inputs:
            model_inputs[key] = original_inputs[key]

    return model_inputs


def infer_modalities(data_item: dict) -> str:
    image_paths = data_item.get("image", [])
    if not isinstance(image_paths, list):
        image_paths = [image_paths]

    modalities = set()
    for img_path in image_paths:
        img_path_str = str(img_path)
        if "FFA" in img_path_str or "ffa" in img_path_str:
            modalities.add("FFA")
        elif "Optos" in img_path_str or "optos" in img_path_str:
            modalities.add("Optos")
        elif "OCT" in img_path_str or "oct" in img_path_str:
            modalities.add("OCT")

    if "text" in data_item and not modalities:
        modalities.add("Text")

    return "+".join(sorted(modalities)) if modalities else "Unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default="/root/autodl-tmp/Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--image-folder", type=str, default="/root/autodl-tmp/dataset")
    parser.add_argument("--save-path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--disable-flash-attn", action="store_true")
    parser.add_argument("--image-min-pixels", type=int, default=256 * 32 * 32)
    parser.add_argument("--image-max-pixels", type=int, default=1280 * 32 * 32)
    parser.add_argument("--image-resized-width", type=int, default=None)
    parser.add_argument("--image-resized-height", type=int, default=None)
    parser.add_argument("--video-min-pixels", type=int, default=None)
    parser.add_argument("--video-max-pixels", type=int, default=None)
    parser.add_argument("--video-resized-width", type=int, default=None)
    parser.add_argument("--video-resized-height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--nframes", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    model_path = str(Path(args.model_path).resolve())
    model_base = str(Path(args.model_base).resolve()) if Path(args.model_base).exists() else args.model_base
    save_path = Path(args.save_path).resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model_name = get_model_name_from_path(model_path)

    processor, model = load_pretrained_model(
        model_path=model_path,
        model_base=model_base,
        model_name=model_name,
        device=args.device,
        device_map="auto",
        load_4bit=args.load_4bit,
        load_8bit=args.load_8bit,
        use_flash_attn=not args.disable_flash_attn,
    )

    try:
        processor = AutoProcessor.from_pretrained(model_path)
    except Exception:
        processor = processor

    tokenizer = processor.tokenizer

    data_args = DataArguments(
        data_path=args.data_path,
        eval_path=args.data_path,
        image_folder=args.image_folder,
        image_min_pixels=args.image_min_pixels,
        image_max_pixels=args.image_max_pixels,
        video_min_pixels=args.video_min_pixels,
        video_max_pixels=args.video_max_pixels,
        image_resized_width=args.image_resized_width,
        image_resized_height=args.image_resized_height,
        video_resized_width=args.video_resized_width,
        video_resized_height=args.video_resized_height,
        fps=args.fps,
        nframes=args.nframes,
    )

    with open(args.data_path, "r", encoding="utf-8") as f:
        raw_data_list = json.load(f)

    if args.max_samples and args.max_samples > 0:
        raw_data_list = raw_data_list[: min(args.max_samples, len(raw_data_list))]

    eval_dataset = SupervisedDataset(
        data_path=raw_data_list,
        processor=processor,
        data_args=data_args,
        model_id=model_base,
    )

    if args.max_samples and args.max_samples > 0:
        eval_dataset = Subset(eval_dataset, list(range(len(raw_data_list))))

    collator = DataCollatorForSupervisedDataset(pad_token_id=tokenizer.pad_token_id)
    dataloader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )

    model.eval()
    device = infer_input_device(model, args.device)

    features = []
    labels = []
    references = []
    sample_ids = []
    modalities = []
    image_paths = []

    running_index = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

            batch_input_ids = batch["input_ids"]
            batch_labels = batch["labels"]
            batch_size = batch_input_ids.shape[0]

            batch_prompt_ids = []
            batch_references = []
            for i in range(batch_size):
                prompt_ids, ref_text = extract_prompt_and_reference(batch_input_ids[i], batch_labels[i], tokenizer)
                batch_prompt_ids.append(prompt_ids)
                batch_references.append(ref_text)

            model_inputs = prepare_generation_inputs(batch_prompt_ids, batch, tokenizer, batch_input_ids.device)
            outputs = model(
                **model_inputs,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )

            last_hidden_state = outputs.hidden_states[-1]

            for i in range(batch_size):
                prompt_len = len(batch_prompt_ids[i])
                feature = last_hidden_state[i, prompt_len - 1, :].detach().float().cpu()
                ref_text = batch_references[i]
                data_item = raw_data_list[running_index]

                label = 1 if normalize_answer(ref_text) == "是" else 0
                sample_id = data_item.get("id", f"sample_{running_index}")
                modality = infer_modalities(data_item)
                imgs = data_item.get("image", [])
                if not isinstance(imgs, list):
                    imgs = [imgs]

                features.append(feature)
                labels.append(label)
                references.append(ref_text)
                sample_ids.append(sample_id)
                modalities.append(modality)
                image_paths.append(imgs)
                running_index += 1

            print(f"[{batch_idx + 1}/{len(dataloader)}] extracted {running_index} samples")

    feature_tensor = torch.stack(features, dim=0)
    label_tensor = torch.tensor(labels, dtype=torch.long)

    save_obj = {
        "features": feature_tensor,
        "labels": label_tensor,
        "references": references,
        "sample_ids": sample_ids,
        "modalities": modalities,
        "image_paths": image_paths,
        "model_path": model_path,
        "model_base": model_base,
        "data_path": str(Path(args.data_path).resolve()),
        "feature_type": "last_prompt_token_last_hidden_state",
        "hidden_size": int(feature_tensor.shape[1]),
        "num_samples": int(feature_tensor.shape[0]),
    }

    torch.save(save_obj, save_path)

    print("=" * 80)
    print("特征提取完成")
    print(f"保存路径: {save_path}")
    print(f"特征矩阵形状: {tuple(feature_tensor.shape)}")
    print(f"标签形状: {tuple(label_tensor.shape)}")
    print(f"阳性样本数: {int(label_tensor.sum().item())}")
    print(f"阴性样本数: {int((label_tensor == 0).sum().item())}")
    print("=" * 80)


if __name__ == "__main__":
    main()
