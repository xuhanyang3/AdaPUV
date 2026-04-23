import argparse
import json
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor, GenerationConfig
from sklearn.metrics import roc_auc_score, roc_curve

from src.constants import IGNORE_INDEX
from src.dataset.sft_dataset import DataCollatorForSupervisedDataset, SupervisedDataset
from src.params import DataArguments
from src.utils import get_model_name_from_path, load_pretrained_model


# 四分类标签定义
CLASS_LABELS = ["A", "B", "C", "D"]
CLASS_NAMES = {
    "A": "后葡萄膜炎 (UV)",
    "B": "糖尿病视网膜病变 (DR)",
    "C": "中心性浆液性脉络膜视网膜病变 (CSC)",
    "D": "正常 (Normal)",
}


def normalize_answer(text: str) -> str:
    """将模型输出归一化为 A/B/C/D"""
    text = (text or "").strip().upper()
    if text in ("A", "B", "C", "D"):
        return text
    # 提取第一个出现的选项字母
    for label in ("A", "B", "C", "D"):
        if label in text:
            return label
    return text  # 无法归一化，原样返回


def compute_4class_metrics(predictions: list[str], references: list[str]) -> dict:
    """计算四分类指标：整体准确率 + 每类 precision/recall/f1"""
    total = len(predictions)
    correct = 0
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    confusion = defaultdict(lambda: defaultdict(int))

    for pred_raw, ref_raw in zip(predictions, references):
        pred = normalize_answer(pred_raw)
        ref  = normalize_answer(ref_raw)
        confusion[ref][pred] += 1
        if pred == ref:
            correct += 1
            tp[ref] += 1
        else:
            fn[ref] += 1
            fp[pred] += 1

    accuracy = correct / total if total else 0.0

    per_class = {}
    for label in CLASS_LABELS:
        p  = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) else 0.0
        r  = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        support = tp[label] + fn[label]
        class_acc = tp[label] / support if support else 0.0
        per_class[label] = {"precision": p, "recall": r, "f1": f1,
                            "accuracy": class_acc,
                            "tp": tp[label], "fp": fp[label], "fn": fn[label],
                            "support": support}

    macro_precision = sum(v["precision"] for v in per_class.values()) / len(CLASS_LABELS)
    macro_recall    = sum(v["recall"]    for v in per_class.values()) / len(CLASS_LABELS)
    macro_f1        = sum(v["f1"]        for v in per_class.values()) / len(CLASS_LABELS)

    total_support      = sum(v["support"] for v in per_class.values())
    weighted_precision = sum(v["precision"] * v["support"] for v in per_class.values()) / total_support if total_support else 0.0
    weighted_recall    = sum(v["recall"]    * v["support"] for v in per_class.values()) / total_support if total_support else 0.0
    weighted_f1        = sum(v["f1"]        * v["support"] for v in per_class.values()) / total_support if total_support else 0.0

    # 打印结果
    print("=" * 70)
    print("四分类评估结果")
    print("=" * 70)
    print(f"  总样本数 : {total}")
    print(f"  正确数   : {correct}")
    print(f"  准确率   : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print()
    print(f"  {'类别':<35} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("  " + "-" * 87)
    for label in CLASS_LABELS:
        name = CLASS_NAMES[label]
        v = per_class[label]
        class_acc = v['tp'] / v['support'] if v['support'] else 0.0
        print(f"  {label}. {name:<31} {class_acc:>10.4f} {v['precision']:>10.4f} {v['recall']:>10.4f} {v['f1']:>10.4f} {v['support']:>10}")
    print("  " + "-" * 87)
    print(f"  {'Macro avg':<35} {'':>10} {macro_precision:>10.4f} {macro_recall:>10.4f} {macro_f1:>10.4f} {total:>10}")
    print(f"  {'Weighted avg':<35} {'':>10} {weighted_precision:>10.4f} {weighted_recall:>10.4f} {weighted_f1:>10.4f} {total:>10}")
    print()
    print("  混淆矩阵 (行=真实, 列=预测):")
    header = f"  {'':>20}" + "".join(f"{f'预测{l}':>10}" for l in CLASS_LABELS)
    print(header)
    print("  " + "-" * (20 + 10 * len(CLASS_LABELS)))
    for ref_label in CLASS_LABELS:
        row = f"  {f'真实{ref_label}':>20}"
        for pred_label in CLASS_LABELS:
            row += f"{confusion[ref_label][pred_label]:>10}"
        print(row)
    print("=" * 70)

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": {r: dict(c) for r, c in confusion.items()},
        "total": total,
        "correct": correct,
    }


def analyze_errors(per_example: list[dict], data_list: list[dict]) -> dict:
    """四分类错例分析"""
    error_matrix     = defaultdict(lambda: defaultdict(list))
    error_by_patient = defaultdict(lambda: {"errors": 0, "total": 0})

    for example in per_example:
        idx  = example["index"]
        pred = example["prediction_norm"]
        ref  = example["reference_norm"]

        data_item   = data_list[idx] if idx < len(data_list) else {}
        image_paths = data_item.get("image", [])
        if not isinstance(image_paths, list):
            image_paths = [image_paths]
        patient_id = data_item.get("id", "unknown")

        modalities = set()
        for img_path in image_paths:
            if "FFA"   in img_path: modalities.add("FFA")
            elif "Optos" in img_path: modalities.add("Optos")
            elif "OCT"   in img_path: modalities.add("OCT")
        modalities_str = "+".join(sorted(modalities)) if modalities else "Unknown"

        error_by_patient[patient_id]["total"] += 1
        if pred != ref:
            error_by_patient[patient_id]["errors"] += 1
            error_matrix[ref][pred].append({
                "index": idx,
                "patient_id": patient_id,
                "modalities": modalities_str,
                "prediction": pred,
                "reference": ref,
                "prediction_raw": example["prediction_raw"],
                "confidence": example.get("confidence"),
                "image_paths": image_paths,
            })

    return {
        "error_matrix": {r: dict(c) for r, c in error_matrix.items()},
        "error_by_patient": dict(error_by_patient),
    }


def print_error_analysis(error_analysis: dict):
    print("\n" + "=" * 80)
    print("错例分析报告（四分类）")
    print("=" * 80)

    error_matrix  = error_analysis["error_matrix"]
    total_errors  = sum(len(cases) for ref_dict in error_matrix.values() for cases in ref_dict.values())
    print(f"\n总错误数: {total_errors}")

    for ref_label in CLASS_LABELS:
        if ref_label not in error_matrix:
            continue
        for pred_label in CLASS_LABELS:
            if pred_label == ref_label:
                continue
            cases = error_matrix[ref_label].get(pred_label, [])
            if not cases:
                continue
            ref_name  = CLASS_NAMES.get(ref_label,  ref_label)
            pred_name = CLASS_NAMES.get(pred_label, pred_label)
            print(f"\n【真实: {ref_label}.{ref_name}  ->  预测: {pred_label}.{pred_name}】  共 {len(cases)} 例")
            print("-" * 80)
            for i, err in enumerate(cases, 1):
                conf_str = f"  置信度: {err['confidence']:.4f}" if err.get("confidence") is not None else ""
                print(f"  {i}. 患者ID: {err['patient_id']}  模态: {err['modalities']}{conf_str}")
                for img in err["image_paths"][:3]:
                    print(f"       - {img}")
                if len(err["image_paths"]) > 3:
                    print(f"       ... 还有 {len(err['image_paths']) - 3} 张图片")

    print(f"\n{'患者ID':<22} {'错误数':>8} {'总数':>8}")
    print("-" * 40)
    error_patients = [(pid, s) for pid, s in error_analysis["error_by_patient"].items() if s["errors"] > 0]
    error_patients.sort(key=lambda x: x[1]["errors"], reverse=True)
    for pid, s in error_patients:
        print(f"{pid:<22} {s['errors']:>8} {s['total']:>8}")
    print("=" * 80)

def extract_prompt_and_reference(input_ids, labels, tokenizer):
    label_mask = labels != IGNORE_INDEX
    answer_start_idx = label_mask.nonzero(as_tuple=True)[0][0].item() if label_mask.any() else len(input_ids)
    prompt_ids = input_ids[:answer_start_idx]
    answer_ids = labels[label_mask]
    reference_text = tokenizer.decode(answer_ids, skip_special_tokens=True)
    return prompt_ids, reference_text


def prepare_generation_inputs(batch_prompt_ids, original_inputs, tokenizer, device):
    batch_size = len(batch_prompt_ids)
    max_prompt_len = max(p.shape[0] for p in batch_prompt_ids)
    padded = torch.full((batch_size, max_prompt_len), tokenizer.pad_token_id,
                        dtype=batch_prompt_ids[0].dtype, device=device)
    masks  = torch.zeros((batch_size, max_prompt_len), dtype=torch.long, device=device)
    for i, prompt in enumerate(batch_prompt_ids):
        padded[i, :len(prompt)] = prompt
        masks[i,  :len(prompt)] = 1
    gen_inputs = {"input_ids": padded, "attention_mask": masks}
    for k in ["pixel_values", "image_grid_thw", "pixel_values_videos",
              "video_grid_thw", "second_per_grid_ts"]:
        if k in original_inputs:
            gen_inputs[k] = original_inputs[k]
    return gen_inputs


def infer_input_device(model, preferred):
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    try:
        return torch.device(preferred)
    except Exception:
        return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description="四分类评估脚本 (ABCD)")
    parser.add_argument("--model-path",   type=str, required=True)
    parser.add_argument("--model-base",   type=str, required=True)
    parser.add_argument("--data-path",    type=str, required=True)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--device",       type=str, default="cuda")
    parser.add_argument("--batch-size",   type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=5)
    parser.add_argument("--load-8bit",  action="store_true")
    parser.add_argument("--load-4bit",  action="store_true")
    parser.add_argument("--disable-flash-attn", action="store_true")
    parser.add_argument("--image-min-pixels",    type=int, default=256 * 32 * 32)
    parser.add_argument("--image-max-pixels",    type=int, default=1280 * 32 * 32)
    parser.add_argument("--image-resized-width",  type=int, default=None)
    parser.add_argument("--image-resized-height", type=int, default=None)
    parser.add_argument("--video-min-pixels",    type=int, default=None)
    parser.add_argument("--video-max-pixels",    type=int, default=None)
    parser.add_argument("--video-resized-width",  type=int, default=None)
    parser.add_argument("--video-resized-height", type=int, default=None)
    parser.add_argument("--fps",      type=int, default=None)
    parser.add_argument("--nframes",  type=int, default=None)
    parser.add_argument("--max-samples",      type=int, default=0)
    parser.add_argument("--save-predictions", type=str, default="")
    parser.add_argument("--error-analysis",    action="store_true", help="启用错例分析")
    parser.add_argument("--compute-confidence", action="store_true", help="计算预测置信度")
    args = parser.parse_args()

    model_path = str(Path(args.model_path).resolve())
    model_base = str(Path(args.model_base).resolve()) if Path(args.model_base).exists() else args.model_base
    model_name = get_model_name_from_path(model_path)

    processor, model = load_pretrained_model(
        model_path=model_path, model_base=model_base, model_name=model_name,
        device=args.device, device_map="auto",
        load_4bit=args.load_4bit, load_8bit=args.load_8bit,
        use_flash_attn=not args.disable_flash_attn,
    )
    try:
        processor = AutoProcessor.from_pretrained(model_path)
    except Exception:
        pass
    tokenizer = processor.tokenizer

    data_args = DataArguments(
        data_path=args.data_path, eval_path=args.data_path,
        image_folder=args.image_folder,
        image_min_pixels=args.image_min_pixels, image_max_pixels=args.image_max_pixels,
        video_min_pixels=args.video_min_pixels, video_max_pixels=args.video_max_pixels,
        image_resized_width=args.image_resized_width, image_resized_height=args.image_resized_height,
        video_resized_width=args.video_resized_width, video_resized_height=args.video_resized_height,
        fps=args.fps, nframes=args.nframes,
    )

    with open(args.data_path, 'r', encoding='utf-8') as f:
        data_list = json.load(f)

    eval_dataset = SupervisedDataset(
        data_path=data_args.eval_path, processor=processor,
        data_args=data_args, model_id=model_base,
    )
    if args.max_samples > 0:
        eval_dataset = Subset(eval_dataset, list(range(min(args.max_samples, len(eval_dataset)))))

    collator   = DataCollatorForSupervisedDataset(pad_token_id=tokenizer.pad_token_id)
    dataloader = DataLoader(eval_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=0, collate_fn=collator)

    generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        output_scores=args.compute_confidence,
        return_dict_in_generate=args.compute_confidence,
    )
    model.generation_config = generation_config
    model.eval()
    device = infer_input_device(model, args.device)

    predictions: list[str] = []
    references:  list[str] = []
    per_example = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            batch_input_ids = batch["input_ids"]
            batch_labels    = batch["labels"]
            batch_size_cur  = batch_input_ids.shape[0]

            batch_prompt_ids = []
            batch_references = []
            for i in range(batch_size_cur):
                prompt_ids, ref_text = extract_prompt_and_reference(
                    batch_input_ids[i], batch_labels[i], tokenizer)
                batch_prompt_ids.append(prompt_ids)
                batch_references.append(ref_text)

            gen_inputs = prepare_generation_inputs(
                batch_prompt_ids, batch, tokenizer, batch_input_ids.device)

            if args.compute_confidence:
                outputs = model.generate(**gen_inputs, generation_config=generation_config)
                generated_ids = outputs.sequences
                scores = outputs.scores
            else:
                generated_ids = model.generate(**gen_inputs, generation_config=generation_config)
                scores = None

            for i in range(batch_size_cur):
                prompt_len = len(batch_prompt_ids[i])
                new_tokens = generated_ids[i][prompt_len:]
                pred_text  = tokenizer.decode(new_tokens, skip_special_tokens=True)

                confidence = None
                if args.compute_confidence and scores is not None and len(scores) > 0:
                    first_token_logits = scores[0][i]
                    probs = F.softmax(first_token_logits, dim=-1)
                    if len(new_tokens) > 0:
                        confidence = probs[new_tokens[0].item()].cpu().item()

                predictions.append(pred_text)
                references.append(batch_references[i])
                example_data = {
                    "index": len(per_example),
                    "prediction_raw":  pred_text,
                    "reference_raw":   batch_references[i],
                    "prediction_norm": normalize_answer(pred_text),
                    "reference_norm":  normalize_answer(batch_references[i]),
                }
                if confidence is not None:
                    example_data["confidence"] = confidence
                per_example.append(example_data)

            if batch_idx % 10 == 0:
                print(f"eval progress: batch {batch_idx}/{len(dataloader)}")

    metrics = compute_4class_metrics(predictions, references)

    error_analysis = None
    if args.error_analysis:
        error_analysis = analyze_errors(per_example, data_list)
        print_error_analysis(error_analysis)

    result = {"metrics": metrics, "args": vars(args)}

    if args.save_predictions:
        out_path = Path(args.save_predictions).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_data = {"metrics": metrics, "per_example": per_example, "args": vars(args)}
        if error_analysis is not None:
            save_data["error_analysis"] = error_analysis
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        print(f"\n已保存预测明细: {out_path}")

    print("\nmetrics_json:", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
