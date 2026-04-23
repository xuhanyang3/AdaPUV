# AdaPUV: Expert-Level Posterior Uveitis Diagnosis via a Vision-Language Model

This repository contains the code for **AdaPUV**, a vision-language framework for **posterior uveitis diagnosis** under **resource-constrained clinical settings**.

The project is built on **Qwen3-VL-8B-Instruct** with **LoRA fine-tuning**, and focuses on multimodal retinal diagnosis using:

- Fundus fluorescein angiography (**FFA**)
- Optical coherence tomography (**OCT**)
- Ultra-widefield imaging (**Optos**)
- Clinical text / chief complaint

The corresponding paper is titled:

**Expert-Level Posterior Uveitis Diagnosis via a Vision-Language Model: A Clinical Transferability Study in Resource-Constrained Settings**

---

## Overview

Posterior uveitis is a rare but potentially blinding inflammatory disease whose diagnosis often depends on multimodal retinal imaging and specialist interpretation. In many real-world settings, however, **FFA may be unavailable**, and expert ophthalmic resources are limited.

To address this problem, we developed **AdaPUV**, an adaptive multimodal diagnostic framework based on a fine-tuned vision-language model.

In our experiments, the framework:

- achieved **96.28% accuracy** and **0.9893 AUROC** on the internal test set,
- outperformed zero-shot medical and ophthalmic baselines,
- showed strong robustness in **external validation**,
- performed competitively against clinicians in a **blinded reader study**,
- and remained effective in **FFA-missing / resource-limited scenarios**.

Detailed experiments are documented in `EXPERIMENT_RECORD.md`.

---

## Main Scripts

### Training

- `scripts/finetune_lora_with_accuracy.sh`  
  Main LoRA fine-tuning script with generative validation metrics.

- `scripts/finetune_lora_with_accuracy_data_scaling.sh`  
  Data scaling experiment for training-set-size ablation.

- `scripts/finetune_lora_with_accuracy_expanded_normal.sh`  
  Training script for the expanded-normal-sample setting.

### Evaluation

- `scripts/eval_test_split_with_error_analysis.sh`  
  Main test-set evaluation with confidence and error analysis.

- `scripts/eval_modality_ablation.sh`  
  Modality ablation across FFA / OCT / Optos / text combinations.

- `scripts/eval_modality_transfer.sh`  
  Cross-modal transfer evaluation.

- `scripts/eval_size_ablation.sh`  
  Evaluation for training-data-size scaling experiments.

- `scripts/eval_4class.sh`  
  Four-class differential diagnosis evaluation.

### Core code

- `src/train/train_sft_with_metrics.py`
- `src/trainer/sft_trainer.py`
- `src/dataset/sft_dataset.py`
- `src/dataset/data_utils.py`

---

## Environment

The main experimental environment is `qw3`.

### Create environment from YAML

```bash
conda env create -f environment.yaml
conda activate qw3
```

### Or install from requirements

```bash
pip install -r requirements.txt
```

Notes:
- Some dependencies such as `deepspeed` and `flash-attn` may require machine-specific installation.
- GPU / CUDA compatibility may vary across systems.

---

## Data

The original medical images and patient-level annotations are **not included** in this repository.

Training and evaluation use patient-level JSON files with multimodal image paths and text conversations. Please adapt:

- `DATA_PATH`
- `EVAL_PATH`
- `IMAGE_FOLDER`

in the scripts to your local setup.

---

## License

See `LICENSE`.
