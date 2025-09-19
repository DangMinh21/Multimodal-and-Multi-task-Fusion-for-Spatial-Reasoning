#!/bin/bash

NNODES=1
NPROC_PER_NODE=2
MASTER_PORT=25001

export CUDA_VISIBLE_DEVICES="0,1"

# https://huggingface.co/a8cheng/SpatialRGPT-VILA1.5-8B
PRETRAINED_MODEL_PATH="a8cheng/SpatialRGPT-VILA1.5-8B" 
 
echo $PRETRAINED_MODEL_PATH

AICITY_DATA_MIXTURE_NAME="PSIW_sft_train" 
echo $AICITY_DATA_MIXTURE_NAME

OUTPUT_DIR="checkpoints/SpatialRGPT-VILA1.5-8B-SFT-SpatialWarehouse-5epochs"
echo $OUTPUT_DIR

PER_DEVICE_TRAIN_BATCH_SIZE=16
GRADIENT_ACCUMULATION_STEPS=2
MAX_MODEL_LENGTH=4096
NUM_TRAIN_EPOCHS=5
LEARNING_RATE=2e-5 
VISION_TOWER="google/siglip-so400m-patch14-384"

# --- QLoRA Specific Parameters ---
BITS=4                     # Enable 4-bit quantization for QLoRA
LORA_ENABLE=True           # Enable LoRA
LORA_R=32                  # LoRA rank 
LORA_ALPHA=32              # LoRA alpha 
LORA_DROPOUT=0.05          # LoRA dropout
DOUBLE_QUANT=True          # Use double quantization (QLoRA specific)
QUANT_TYPE="nf4"           # Quantization type: "nf4" or "fp4"

# --- Fine-tuning Specific Parameters ---
TUNE_LLM_LORA=True          # Apply LoRA to the LLM
TUNE_VISION_TOWER=False     # Typically freeze vision tower
TUNE_MM_PROJECTOR=True      # Often beneficial to tune the projector
TUNE_REGION_EXTRACTOR=True  # Also beneficial for spatial tasks
TUNE_LANGUAGE_MODEL=False

# --- Environment Variables ---
export WANDB_PROJECT="VLM_SFT_3D-Region_Enhanced" 
export MASTER_ADDR="127.0.0.1" 

# Ensure output directory exists
mkdir -p $OUTPUT_DIR

torchrun --nnodes=$NNODES --nproc_per_node=$NPROC_PER_NODE --master_port=$MASTER_PORT \
    llava/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path "$PRETRAINED_MODEL_PATH" \
    --version llama_3 \
    --data_mixture "$AICITY_DATA_MIXTURE_NAME" \
    --vision_tower "$VISION_TOWER" \
    --mm_vision_select_feature cls_patch \
    --mm_projector mlp_downsample \
    --enable_region True \
    --enable_depth True \
    --region_extractor regiongpt \
    --bits $BITS \
    --lora_enable $LORA_ENABLE \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout $LORA_DROPOUT \
    --lora_llm $TUNE_LLM_LORA \
    --double_quant $DOUBLE_QUANT \
    --quant_type "$QUANT_TYPE" \
    --tune_vision_tower $TUNE_VISION_TOWER \
    --tune_mm_projector $TUNE_MM_PROJECTOR \
    --tune_language_model $TUNE_LANGUAGE_MODEL \
    --tune_region_extractor $TUNE_REGION_EXTRACTOR \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio resize \
    --bf16 True \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs $NUM_TRAIN_EPOCHS \
    --per_device_train_batch_size $PER_DEVICE_TRAIN_BATCH_SIZE \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
    --evaluation_strategy "no" \
    --eval_steps 10 \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --learning_rate $LEARNING_RATE \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length $MAX_MODEL_LENGTH \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --vflan_no_system_prompt True \
    --report_to wandb \

echo "Fine-tuning script for AI City Challenge finished."