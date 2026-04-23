import argparse
import json
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor, GenerationConfig

from src.constants import IGNORE_INDEX
from src.dataset.sft_dataset import DataCollatorForSupervisedDataset, SupervisedDataset
from src.params import DataArguments
from src.utils import get_model_name_from_path, load_pretrained_model


def get_binary_answer_token_ids(tokenizer) -> tuple[int, int]:
    yes_ids = tokenizer.encode("是", add_special_tokens=False)
    no_ids = tokenizer.encode("否", add_special_tokens=False)

    if not yes_ids or not no_ids:
        raise ValueError("无法从 tokenizer 中找到 '是' 或 '否' 的 token id")

    if len(yes_ids) != 1 or len(no_ids) != 1:
        print(
            "[WARN] '是' 或 '否' 被分成了多个 token，当前按第一个 token 计算二分类阳性概率。"
        )

    return yes_ids[0], no_ids[0]


def compute_positive_probability(first_token_logits: torch.Tensor, yes_token_id: int, no_token_id: int) -> tuple[float, float]:
    pair_logits = torch.stack([
        first_token_logits[yes_token_id],
        first_token_logits[no_token_id],
    ])
    pair_probs = F.softmax(pair_logits, dim=0)
    return pair_probs[0].item(), pair_probs[1].item()


def compute_roc_curve_and_auc(labels: list[int], scores: list[float]) -> tuple[list[dict], float | None]:
    if not labels or len(set(labels)) < 2:
        return [], None

    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    pos_total = sum(labels)
    neg_total = len(labels) - pos_total

    tp = 0
    fp = 0
    roc_points = [{"threshold": float("inf"), "tpr": 0.0, "fpr": 0.0, "tp": 0, "fp": 0}]

    idx = 0
    while idx < len(pairs):
        threshold = pairs[idx][0]
        while idx < len(pairs) and pairs[idx][0] == threshold:
            _, label = pairs[idx]
            if label == 1:
                tp += 1
            else:
                fp += 1
            idx += 1

        tpr = tp / pos_total if pos_total else 0.0
        fpr = fp / neg_total if neg_total else 0.0
        roc_points.append({
            "threshold": threshold,
            "tpr": tpr,
            "fpr": fpr,
            "tp": tp,
            "fp": fp,
        })

    auc = 0.0
    for p1, p2 in zip(roc_points[:-1], roc_points[1:]):
        auc += (p2["fpr"] - p1["fpr"]) * (p1["tpr"] + p2["tpr"]) / 2

    return roc_points, auc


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


def analyze_errors(per_example: list[dict], data_list: list[dict]) -> dict:
    """
    错例分析
    """
    error_analysis = {
        "false_positives": [],  # 假阳性：预测"是"，实际"否"
        "false_negatives": [],  # 假阴性：预测"否"，实际"是"
        "error_by_patient": defaultdict(lambda: {"fp": 0, "fn": 0, "total": 0}),
    }
    
    for example in per_example:
        idx = example["index"]
        pred = example["prediction_norm"]
        ref = example["reference_norm"]
        
        # 获取原始数据信息
        if idx < len(data_list):
            data_item = data_list[idx]
            image_paths = data_item.get("image", [])
            # 确保是列表
            if not isinstance(image_paths, list):
                image_paths = [image_paths]
            patient_id = data_item.get("id", "unknown")
            
            # 统计包含的模态
            modalities = set()
            for img_path in image_paths:
                if "FFA" in img_path or "ffa" in img_path:
                    modalities.add("FFA")
                elif "Optos" in img_path or "optos" in img_path:
                    modalities.add("Optos")
                elif "OCT" in img_path or "oct" in img_path:
                    modalities.add("OCT")
            modalities_str = "+".join(sorted(modalities)) if modalities else "Unknown"
        else:
            image_paths = []
            patient_id = "unknown"
            modalities_str = "Unknown"
        
        # 统计错误
        if pred != ref:
            error_info = {
                "index": idx,
                "patient_id": patient_id,
                "image_paths": image_paths,
                "modalities": modalities_str,
                "prediction": pred,
                "reference": ref,
                "prediction_raw": example["prediction_raw"],
                "reference_raw": example["reference_raw"],
                "confidence": example.get("confidence", None),
            }
            
            if ref == "是" and pred == "否":
                # 假阴性（漏诊）
                error_analysis["false_negatives"].append(error_info)
                error_analysis["error_by_patient"][patient_id]["fn"] += 1
            elif ref == "否" and pred == "是":
                # 假阳性（误诊）
                error_analysis["false_positives"].append(error_info)
                error_analysis["error_by_patient"][patient_id]["fp"] += 1
        
        # 统计总数
        error_analysis["error_by_patient"][patient_id]["total"] += 1
    
    return error_analysis


def print_error_analysis(error_analysis: dict):
    """
    打印错例分析结果
    """
    print("\n" + "=" * 80)
    print("错例分析报告")
    print("=" * 80)
    
    # 1. 假阳性分析
    fp_list = error_analysis["false_positives"]
    print(f"\n【假阳性 (False Positives)】- 预测\"是\"，实际\"否\" - 共 {len(fp_list)} 例")
    print("-" * 80)
    if fp_list:
        for i, err in enumerate(fp_list, 1):
            print(f"\n{i}. 患者ID: {err['patient_id']}")
            print(f"   模态组合: {err['modalities']}")
            print(f"   预测: {err['prediction_raw']} → {err['prediction']}")
            print(f"   实际: {err['reference_raw']} → {err['reference']}")
            if err.get('confidence') is not None:
                print(f"   置信度: {err['confidence']:.4f}")
            print(f"   图像列表:")
            for img_path in err['image_paths'][:5]:  # 最多显示5张图片
                print(f"     - {img_path}")
            if len(err['image_paths']) > 5:
                print(f"     ... 还有 {len(err['image_paths']) - 5} 张图片")
    
    # 2. 假阴性分析
    fn_list = error_analysis["false_negatives"]
    print(f"\n【假阴性 (False Negatives)】- 预测\"否\"，实际\"是\" - 共 {len(fn_list)} 例")
    print("-" * 80)
    if fn_list:
        for i, err in enumerate(fn_list, 1):
            print(f"\n{i}. 患者ID: {err['patient_id']}")
            print(f"   模态组合: {err['modalities']}")
            print(f"   预测: {err['prediction_raw']} → {err['prediction']}")
            print(f"   实际: {err['reference_raw']} → {err['reference']}")
            if err.get('confidence') is not None:
                print(f"   置信度: {err['confidence']:.4f}")
            print(f"   图像列表:")
            for img_path in err['image_paths'][:5]:
                print(f"     - {img_path}")
            if len(err['image_paths']) > 5:
                print(f"     ... 还有 {len(err['image_paths']) - 5} 张图片")
    
    # 3. 按患者统计（只显示有错误的患者）
    print(f"\n【按患者统计错误】")
    print("-" * 80)
    print(f"{'患者ID':<20} {'假阳性':<8} {'假阴性':<8} {'总错误':<8}")
    print("-" * 80)
    
    error_patients = [(pid, stats) for pid, stats in error_analysis["error_by_patient"].items() 
                      if stats["fp"] + stats["fn"] > 0]
    error_patients.sort(key=lambda x: x[1]["fp"] + x[1]["fn"], reverse=True)
    
    for patient_id, stats in error_patients:
        fp = stats["fp"]
        fn = stats["fn"]
        total_errors = fp + fn
        print(f"{patient_id:<20} {fp:<8} {fn:<8} {total_errors:<8}")
    
    print("=" * 80)


def compute_binary_metrics(predictions: list[str], references: list[str]) -> dict:
    correct = 0
    total = len(predictions)
    tp = fp = fn = tn = 0

    for pred, ref in zip(predictions, references):
        pred_norm = normalize_answer(pred)
        ref_norm = normalize_answer(ref)

        if pred_norm == ref_norm:
            correct += 1

        if ref_norm == "是":
            if pred_norm == "是":
                tp += 1
            else:
                fn += 1
        else:
            if pred_norm == "是":
                fp += 1
            else:
                tn += 1

    accuracy = correct / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print("=" * 60)
    print("评估结果:")
    print(f"  总样本数: {total}")
    print(f"  正确数: {correct}")
    print(f"  准确率: {accuracy:.4f}")
    print(f"  精确率: {precision:.4f}")
    print(f"  召回率: {recall:.4f}")
    print(f"  F1 分数: {f1:.4f}")
    print("")
    print("混淆矩阵:")
    print(f"  TP (预测是，实际是): {tp}")
    print(f"  FP (预测是，实际否): {fp}")
    print(f"  FN (预测否，实际是): {fn}")
    print(f"  TN (预测否，实际否): {tn}")
    print("=" * 60)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "total": total,
        "correct": correct,
    }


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

    gen_inputs = {"input_ids": padded_prompts, "attention_mask": attention_masks}

    for k in ["pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts"]:
        if k in original_inputs:
            gen_inputs[k] = original_inputs[k]

    return gen_inputs


def infer_input_device(model: torch.nn.Module, preferred: str) -> torch.device:
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    try:
        return torch.device(preferred)
    except Exception:
        return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, required=True)
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=10)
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
    parser.add_argument("--save-predictions", type=str, default="")
    parser.add_argument("--error-analysis", action="store_true", help="启用错例分析")
    parser.add_argument("--compute-confidence", action="store_true", help="计算预测置信度")
    args = parser.parse_args()

    model_path = str(Path(args.model_path).resolve())
    model_base = str(Path(args.model_base).resolve()) if Path(args.model_base).exists() else args.model_base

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
    yes_token_id, no_token_id = get_binary_answer_token_ids(tokenizer)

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

    # 加载原始数据（用于错例分析）
    with open(args.data_path, 'r', encoding='utf-8') as f:
        data_list = json.load(f)

    eval_dataset = SupervisedDataset(
        data_path=data_args.eval_path,
        processor=processor,
        data_args=data_args,
        model_id=model_base,
    )

    if args.max_samples and args.max_samples > 0:
        eval_dataset = Subset(eval_dataset, list(range(min(args.max_samples, len(eval_dataset)))))

    collator = DataCollatorForSupervisedDataset(pad_token_id=tokenizer.pad_token_id)
    dataloader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )

    generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        output_scores=args.compute_confidence,
        return_dict_in_generate=args.compute_confidence,
    )

    model.generation_config = generation_config

    model.eval()
    device = infer_input_device(model, args.device)

    predictions: list[str] = []
    references: list[str] = []
    positive_labels: list[int] = []
    positive_probabilities: list[float] = []
    per_example = []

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

            gen_inputs = prepare_generation_inputs(batch_prompt_ids, batch, tokenizer, batch_input_ids.device)
            
            # 生成预测
            if args.compute_confidence:
                outputs = model.generate(**gen_inputs, generation_config=generation_config)
                generated_ids = outputs.sequences
                scores = outputs.scores  # tuple of tensors, each shape (batch_size, vocab_size)
            else:
                generated_ids = model.generate(**gen_inputs, generation_config=generation_config)
                scores = None

            for i in range(batch_size):
                prompt_len = len(batch_prompt_ids[i])
                new_tokens = generated_ids[i][prompt_len:]
                pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
                
                # 计算置信度与标准二分类阳性概率
                confidence = None
                positive_probability = None
                negative_probability = None
                if args.compute_confidence and scores is not None and len(scores) > 0:
                    # 获取第一个生成token的logits
                    first_token_logits = scores[0][i]  # shape: (vocab_size,)
                    probs = F.softmax(first_token_logits, dim=-1)

                    positive_probability, negative_probability = compute_positive_probability(
                        first_token_logits,
                        yes_token_id,
                        no_token_id,
                    )
                    positive_labels.append(1 if normalize_answer(batch_references[i]) == "是" else 0)
                    positive_probabilities.append(positive_probability)
                    
                    # 获取预测token的概率（保留为原置信度字段）
                    if len(new_tokens) > 0:
                        pred_token_id = new_tokens[0].item()
                        confidence = probs[pred_token_id].cpu().item()
                else:
                    positive_labels.append(1 if normalize_answer(batch_references[i]) == "是" else 0)
                    positive_probabilities.append(None)
                
                predictions.append(pred_text)
                references.append(batch_references[i])
                
                example_data = {
                    "index": len(per_example),
                    "prediction_raw": pred_text,
                    "reference_raw": batch_references[i],
                    "prediction_norm": normalize_answer(pred_text),
                    "reference_norm": normalize_answer(batch_references[i]),
                }
                
                if confidence is not None:
                    example_data["confidence"] = confidence
                if positive_probability is not None:
                    example_data["positive_probability"] = positive_probability
                    example_data["negative_probability"] = negative_probability
                
                per_example.append(example_data)

            if batch_idx % 10 == 0:
                print(f"eval progress: batch {batch_idx}/{len(dataloader)}")

    metrics = compute_binary_metrics(predictions, references)

    roc_curve = []
    auc_score = None
    valid_roc_pairs = [
        (label, score)
        for label, score in zip(positive_labels, positive_probabilities)
        if score is not None
    ]
    if valid_roc_pairs:
        roc_labels = [label for label, _ in valid_roc_pairs]
        roc_scores = [score for _, score in valid_roc_pairs]
        roc_curve, auc_score = compute_roc_curve_and_auc(roc_labels, roc_scores)
        if auc_score is not None:
            metrics["auc"] = auc_score
            print(f"  AUC: {auc_score:.4f}")
    
    # 错例分析
    if args.error_analysis:
        error_analysis = analyze_errors(per_example, data_list)
        print_error_analysis(error_analysis)
    
    result = {"metrics": metrics, "args": vars(args)}

    if args.save_predictions:
        out_path = Path(args.save_predictions).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        save_data = {
            "metrics": metrics,
            "per_example": per_example,
            "args": vars(args),
            "roc_curve": roc_curve,
        }
        
        # 如果启用错例分析，也保存到文件
        if args.error_analysis:
            # 转换 defaultdict 为普通 dict
            save_data["error_analysis"] = {
                "false_positives": error_analysis["false_positives"],
                "false_negatives": error_analysis["false_negatives"],
                "error_by_patient": dict(error_analysis["error_by_patient"]),
            }

        if auc_score is not None:
            save_data["auc"] = auc_score
        
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        print(f"\n已保存预测明细和错例分析: {out_path}")

    print("\nmetrics_json:", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
