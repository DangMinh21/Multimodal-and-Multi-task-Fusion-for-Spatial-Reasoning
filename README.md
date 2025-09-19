# Multimodal and Multi-task Fusion for Spatial Reasoning
---

<!-- [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) -->
<!-- [![arXiv](https://img.shields.io/badge/arXiv-24XX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/24XX.XXXXX)  -->
<!-- [![Conference](https://img.shields.io/badge/CVPRV-2025-blue.svg)](https://cvpr.thecvf.com/Conferences/2025/Workshops) -->
[![Challenge](https://img.shields.io/badge/AI%20City%20Challenge%202025-Track%203-green.svg)](https://www.aicitychallenge.org/2025-track3/) [![Hugging Face Repo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Repo-blue)](https://huggingface.co/collections/DangMinh21/multimodal-and-multi-task-fusion-for-spatial-reasoning-68a3f2bf3fde8f0f95a7d2a0)

This repository contains the official implementation for the paper **"Multimodal and Multi-task Fusion for Spatial Reasoning"**, presented at the ICCV 2025 AI City Challenge Workshop.

<!-- by Van-Minh DANG and Thanh-Sach LE from Ho Chi Minh City University of Technology (HCMUT) -->

Our work introduces an enhanced Vision-Language Model (VLM) for fine-grained spatial understanding in complex warehouse environments. Our baseline model secured **2nd place** in Track 3 of the AI City Challenge 2025, and our final enhanced model demonstrates state-of-the-art performance on the validation set.

---
## Architecture Overview

The model integrates our `Region Feature Enhancer` and `Region Classifier` into the SpatialRGPT pipeline. The enhancer fuses RGB and depth features, which are then projected along with global image features into a LLaMA3-8B LLM for spatial reasoning.

<div style="text-align: center;">
  <img src="figures/architecture.png" alt="Architecture Diagram" width="700"/>
</div>

---

## Setup and Installation

1. Clone the Repository
    ```bash
    git clone https://github.com/DangMinh21/Multimodal-and-Multi-task-Fusion-for-Spatial-Reasoning.git
    cd Multimodal-and-Multi-task-Fusion-for-Spatial-Reasoning
    ```
2. Install [Anaconda Distribution](https://www.anaconda.com/docs/getting-started/miniconda/install#linux-2)
3. Install the necessary Python packages in the environment named `esrgpt`
    ```bash
    ./environment_setup.sh esrgpt
    conda activate esrgpt
    ```
---

## Dataset

This work utilizes the **PhysicalAI Spatial Intelligence Warehouse Dataset** from the AI City Challenge 2025.

1.  Download the dataset from its [Hugging Face page](https://huggingface.co/datasets/nvidia/PhysicalAI-Spatial-Intelligence-Warehouse).
2.  Unzip and place the dataset into a `./datasets` directory in the root of this project.
3. Run the preprocessing script to prepare the data for our model.
    ```bash
    python preprocessing_warehouse_dataset.py
    ```
You can download preprocessed data from [here](https://drive.google.com/drive/folders/10RSCAa-fZYIVx4CuxrKrYfFUHsHUk8jf?usp=sharing).
Your directory structure should look like this:

```
Multimodal-and-Multi-task-Fusion-for-Spatial-Reasoning
  ├── datasets
    ├──PhysicalAI-Spatial-Intelligence-Warehouse
      ├── train
      │   ├── depths
      │   │   ├── <frame_id1>_depth.png
      |   |   |    ...
      │   │   └── <frame_idn>_depth.png
      │   └── images
      │       ├── <frame_id1>.png
      |       |    ...
      │       └── <frame_idn>.png
      ├── val
      │   ├── depths
      │   └── images
      ├── test
      │   ├── depths
      │   └── images
      ├── formatted_dataset
      │   ├── train.json
      │   ├── val.json
      │   └── test.json
      ├── train.json
      ├── val.json
      └── test.json
```

---

## Training
Our model is trained using a four-stage paradigm. You can run each stage using the provided scripts. Make sure to adjust the configuration files as needed.

#### Train baseline model
In this phase, We finetune SpatialRGPT model on the preprocessed dataset using QLoRA. You can download checkpoint from [here](https://huggingface.co/collections/DangMinh21/multimodal-and-multi-task-fusion-for-spatial-reasoning-68a3f2bf3fde8f0f95a7d2a0).
```bash
# 1. Create checkpoints
mkdir checkpoints

# 2. Finetune SpatialRGPT using QLoRA
bash scripts/srgpt/llama3_8b/0_sft_spatial_warehouse.sh

# 3. Merge LoRA adapters
python llava/eval/load_and_merge_model.py \
    --model_base "a8cheng/SpatialRGPT-VILA1.5-8B" \
    --model_path "checkpoints/SpatialRGPT-VILA1.5-8B-SFT-SpatialWarehouse-5epochs" \
    --model_name "model-lora" \
    --merged_model_save_path "checkpoints/SpatialRGPT-VILA1.5-8B-SFT-SpatialWarehouse-5epochs-merge"
```
#### Stage 1: Pre-training the Region Feature Enhancer
```bash
bash scripts/srgpt/llama3_8b/1_pretrain_region_feature_enhancer.sh
```

#### Stage 2: Joint Training of Visual Modules and LLM
```bash
# 1. Finetune using QLoRA
bash scripts/srgpt/llama3_8b/2_align.sh

# 2. Merge LoRA adapters
python llava/eval/load_and_merge_model.py \
    --model_base "checkpoints/SpatialRGPT-VILA1.5-8B-phase1-warmup-enhancer" \
    --model_path "checkpoints/SpatialRGPT-VILA1.5-8B-phase2-align-enhancer" \
    --model_name "model-lora" \
    --merged_model_save_path "checkpoints/SpatialRGPT-VILA1.5-8B-phase2-align-enhancer-merge"
```

#### Stage 3: Region Classifier Training
```bash
bash scripts/srgpt/llama3_8b/3_train_region_classifier.sh
```

#### Stage 4: Full Multitask Fine-tuning
```bash
# 1. Finetune using QLoRA
bash scripts/srgpt/llama3_8b/4_finetune_with_multitask.sh

# 2. Merge LoRA adapters
python llava/eval/load_and_merge_model.py \
    --model_base "checkpoints/SpatialRGPT-VILA1.5-8B-phase3-enhancer-region-classifier" \
    --model_path "checkpoints/SpatialRGPT-VILA1.5-8B-phase4-enhancer-multitask" \
    --model_name "model-lora" \
    --merged_model_save_path "checkpoints/SpatialRGPT-VILA1.5-8B-phase4-enhancer-multitask-merge"
```

## Inference
After training each stage, you can run below script to get answer of model by replace arguments properly. At Stage the model trained using LoRA (Finetune, Stage 2, Stage 4), set <model_path> to ```"model-lora"```, else set to ```None```.
```bash
python llava/eval/inference_spatial_enhanced_region.py \
    --model_base <model_base> \
    --model_path <model_path> \
    --model_name <model_name> \
    --data_path <data_path> \
    --output_file <output_file>

```
Example: get answer of baseline model on test set, we set:
* <model_base>: "a8cheng/SpatialRGPT-VILA1.5-8B"
* <model_path>: "checkpoints/SpatialRGPT-VILA1.5-8B-SFT-SpatialWarehouse-5epochs"
* <model_name>: "model-lora"
* <data_path>: "datasets/PhysicalAI-Spatial-Intelligence-Warehouse/formatted_dataset/test.json"
* <output_file>: "datasets/PhysicalAI-Spatial-Intelligence-Warehouse/outputs/prediction_test_baseline.json"
## Post-processing
Our post-processing pipeline includes a high-accuracy DistilBERT-based question classifier what we finetune on the train dataset to ensure robust answer extraction.
1. Download the question classifier from [here](https://huggingface.co/DangMinh21/category_classifier_model).
2. Run postprocessing script to get the normalized answer from model answer for evaluation. Gain 100% accuracy on val dataset.
```bash
python llava/eval/get_submission.py \
    --prediction_path <prediction_path> \
    --submission_path <submission_path>
```
Example: to get submission for the baseline model from answer of model on the Inference above, we set:
* <prediction_path>: "datasets/PhysicalAI-Spatial-Intelligence-Warehouse/outputs/prediction_test_baseline.json"
* <submission_path>: "datasets/PhysicalAI-Spatial-Intelligence-Warehouse/outputs/submission_test_baseline.json"

### Evaluation
Test dataset have no normalized answer for evaluation.
We can evaluate a trained checkpoint on the validation set, run the following command:

```bash
python datasets/PhysicalAI-Spatial-Intelligence-Warehouse/utils/compute_scores.py \
    --gt_path 'datasets/PhysicalAI-Spatial-Intelligence-Warehouse/val.json' \
    --pred_path <pred_path>
```
Example: to evaluate on val dataset
<pred_path>: "datasets/PhysicalAI-Spatial-Intelligence-Warehouse/outputs/submission_val_baseline.json"

---

<!-- ## Results
### Validation Set Performance
Our staged training approach shows consistent improvement over the baseline on the validation set.
*Table 2: Validation results across training stages, demonstrating the effectiveness of our proposed modules*.
| Stage      | Count (Acc@10) | Dist. (Acc@10) | L/R (Acc) | MCQ (Acc) | Overall (%) |
| :--------- | :------------: | :------------: | :-------: | :-------: | :---------: |
| **Baseline** |     88.60      |     80.86      |   99.80   |   94.52   |    90.95    |
| **Phase 1** |     93.80      |     84.57      |   99.80   |   93.86   |    93.01    |
| **Phase 2** |     94.60      |     85.39      |   99.80   |   96.05   |    93.98    |
| **Phase 4** |   **95.40** |   **85.39** | **99.80** | **96.71** |  **94.34** |


### Leaderboard Results (Hidden Test Set)
The following result was achieved using our **baseline model** and secured 2nd place in the challenge.
*Table 3: Leaderboard results on the hidden test set.*
| Rank | Team Name   | Score (%) |
| :--: | :---------- | :-------: |
| 1    | UWIPL\_ETRI | 95.8638   |
| 2    | HCMUT.VNU (ours)   | 91.9735   |
| 3    | Embia       | 90.6772   |

--- -->

<!-- ## Citation

If you find our work useful in your research, please consider citing our paper:

```bibtex
@inproceedings{dang2025multimodal,
  title={Multimodal and Multi-task Fusion for Spatial Reasoning},
  author={Dang, Van-Minh and Le, Thanh-Sach},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  year={2025},
  note={AI City Challenge}
}
```

--- -->

## Acknowledgements

We extend our gratitude to Ho Chi Minh City University of Technology (HCMUT), VNU-HCM for their support. We also thank the Data Science Laboratory (DsciLab) and High Performance Computing Laboratory (HPCLab) at HCMUT for providing the necessary computational resources for our experiments.

Our implementation is built upon the official codebase of [SpatialRGPT](https://github.com/AnjieCheng/SpatialRGPT). We thank the original authors for making their code publicly available.
