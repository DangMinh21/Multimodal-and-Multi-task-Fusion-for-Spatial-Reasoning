import torch
import os
import sys
import argparse
from transformers import AutoTokenizer
from peft import PeftModel

# Ensure the project root is in the path
sys.path.insert(0, os.path.abspath("."))

from llava.model import LlavaLlamaRegionEnhanceModel, LlavaLlamaRegionEnhanceConfig
from llava.model.builder import load_pretrained_model


def merge_models(model_base: str, model_path: str, model_name: str, merged_model_save_path: str):
    """
    Loads a base model, applies LoRA adapters and non-LoRA weights from a checkpoint,
    merges them, and saves the final model.
    """
    
    if merged_model_save_path is None:
        merged_model_save_path = f"{model_path}-merge"
        os.makedirs(merged_model_save_path, exist_ok=True)

    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=model_path,
        model_name=model_name,
        model_base=model_base,
    )

    model.save_pretrained(merged_model_save_path)
    tokenizer.save_pretrained(merged_model_save_path)

    print(f"\nSuccess! Merged model is saved at: {merged_model_save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load a base model, merge its LoRA adapter, and save the final model.")
    
    parser.add_argument(
        "--model_base", 
        type=str, 
        default="a8cheng/SpatialRGPT-VILA1.5-8B",
        help="Path or HuggingFace repo ID of the base model."
    )
    parser.add_argument(
        "--model_path", 
        type=str, 
        default="checkpoints/SpatialRGPT-VILA1.5-8B-SFT-SpatialWarehouse-5epochs",
        help="Path to the directory containing the LoRA checkpoint (adapter_model.bin)."
    )
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="model-lora",
        help="Type of model that helps load the model."
    )
    parser.add_argument(
        "--merged_model_save_path",
        type=str,
        default="checkpoints/SpatialRGPT-VILA1.5-8B-SFT-SpatialWarehouse-5epochs-merge",
        help="Optional: The path to save the final merged model. If not provided, it's derived from --model_path."
    )

    args = parser.parse_args()

    merge_models(
        model_base=args.model_base,
        model_path=args.model_path,
        model_name=args.model_name,
        merged_model_save_path=args.model_path + "-merge"
    )