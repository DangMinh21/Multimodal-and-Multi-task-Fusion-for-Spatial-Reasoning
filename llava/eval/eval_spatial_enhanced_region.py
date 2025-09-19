
import os
import sys
import json
import argparse
from tqdm import tqdm
from typing import Any, Dict, List
from dataclasses import dataclass
import copy

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from peft import PeftModel

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.mm_utils import process_image, process_depth, process_masks, tokenizer_image_token
from llava.model import LlavaLlamaRegionEnhanceModel, LlavaLlamaRegionEnhanceConfig
from llava.train.args import DataArguments
from llava import conversation as conversation_lib
from accelerate import Accelerator
from llava.model.builder import load_pretrained_model
from llava.train.transformer_normalize_monkey_patch import patch_normalize_preprocess
patch_normalize_preprocess()


from llava.constants import (
    DEFAULT_DEPTH_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_PATCH_TOKEN,
    DEFAULT_MASK_TOKEN,
)

class InferenceDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        image_folder: str,
        tokenizer: AutoTokenizer,
        data_args: DataArguments,
    ):
        super().__init__()
        print(f"Loading Spatial Warehouse Dataset from {data_path}")
        try:
            with open(data_path, "r") as f:
                self.list_data_dict = [json.loads(line) for line in f]
        except json.JSONDecodeError:
            with open(data_path, "r") as f:
                self.list_data_dict = json.load(f)
        print(f"Total SpatialWarehouse Samples {len(self.list_data_dict)} load from: {data_path}")
        
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.rgb_image_folder = os.path.join(image_folder, "images")
        self.depth_image_folder = os.path.join(image_folder, "depths")
        conversation_lib.default_conversation = conv_templates[data_args.conv_mode]

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i) -> Dict[str, Any]:
        sources = self.list_data_dict[i]
        
        sample_id = sources.get("id", f"sample_{i}")
        question = sources.get("conversations", [{}])[0].get("value", "")

        # rgb
        image_file = sources.get("image")
        image_tensor, image_info = process_image(image_file, self.data_args, self.rgb_image_folder, return_info=True)

        # depth
        depth_file = image_file.split(".")[0] + "_depth.png"
        depth_tensor = process_depth(depth_file, self.data_args, self.depth_image_folder)

        # masks
        masks_tensor = process_masks([sources], self.data_args, image_info)

        # conversation
        human_prompt = question
        if not human_prompt.strip().startswith(DEFAULT_IMAGE_TOKEN):
            human_prompt = DEFAULT_IMAGE_TOKEN + "\n" + human_prompt

        conv = conversation_lib.default_conversation.copy()
        conv.append_message(conv.roles[0], human_prompt)
        conv.append_message(conv.roles[1], None)
        prompt_for_model = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt_for_model, self.tokenizer, return_tensors="pt")
        
        data_dict = {
            "id": sample_id,
            "input_ids": input_ids.squeeze(),
            "image": image_tensor,
            "depth": depth_tensor,
            "masks": masks_tensor,
            "question": question,
            "prompt_for_model": prompt_for_model,
        }
        return data_dict

@dataclass
class InferenceDataCollator:
    tokenizer: AutoTokenizer

    def __call__(self, instances: List[Dict]) -> Dict[str, torch.Tensor]:
        input_ids = [ins["input_ids"] for ins in instances]
        padded_input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        attention_mask = padded_input_ids.ne(self.tokenizer.pad_token_id)

        batch = {
            "input_ids": padded_input_ids,
            "attention_mask": attention_mask,
            "ids": [ins["id"] for ins in instances],
            "questions": [ins["question"] for ins in instances],
            "images": torch.stack([ins["image"] for ins in instances]),
            "depths": torch.stack([ins["depth"] for ins in instances]),
            "masks": [ins["masks"] for ins in instances],
            "prompt_for_models": [ins["prompt_for_model"] for ins in instances]
        }
        return batch

def main(args):
    model_base = "a8cheng/SpatialRGPT-VILA1.5-8B"
    model_path = "checkpoints/SpatialRGPT-VILA1.5-8B-SFT-SpatialWarehouse-5epochs"
    model_name = "model-lora"

    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=args.model_path,
        model_name=args.model_name,
        model_base=args.model_base,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if hasattr(model, 'generation_config'):
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        if model.generation_config.eos_token_id is None:
            model.generation_config.eos_token_id = tokenizer.eos_token_id
    else:
        from transformers import GenerationConfig
        model.generation_config = GenerationConfig.from_model_config(model.config)
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id
  
    if hasattr(model.llm.config, "tokenizer_padding_side"):
        model.llm.config.tokenizer_padding_side = "left"
    
    data_args = DataArguments()
    data_args.image_processor = image_processor
    data_args.conv_mode='llama_3'
    data_args.is_multimodal=True 

    inference_dataset = InferenceDataset(
        data_path=args.data_path, #"datasets/PhysicalAI-Spatial-Intelligence-Warehouse/formatted_dataset/val_aicity_srgpt.jsonl",
        image_folder=args.image_folder, #"datasets/PhysicalAI-Spatial-Intelligence-Warehouse/val",
        tokenizer=tokenizer,
        data_args=data_args,
    )
    
    data_collator = InferenceDataCollator(tokenizer=tokenizer)
    dataloader = DataLoader(
        inference_dataset,
        batch_size=8, # You can adjust this batch size
        num_workers=0,
        collate_fn=data_collator,
        pin_memory=True,
    )

    results = []
    for i, batch in enumerate(tqdm(dataloader)):
        input_ids = batch["input_ids"].to(model.device)
        attention_mask = batch["attention_mask"].to(model.device)
        images = batch["images"].to(model.device, dtype=model.dtype)
        depths = batch["depths"].to(model.device, dtype=model.dtype)
        masks = [mask.to(model.device, dtype=model.dtype) for mask in batch["masks"]]
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images=images,
                depths=depths,
                masks=masks,
                do_sample=False,
                num_beams=1,
                max_new_tokens=512,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id
            )
        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        for i in range(len(outputs)):
            results.append({
                "id": batch["ids"][i],
                "question": batch["questions"][i],
                "model_answer": outputs[i].strip()
            })
            
    output_file = args.output_file #"datasets/PhysicalAI-Spatial-Intelligence-Warehouse/outputs/eval/prediction_val_baseline_final.json"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Inference complete: {len(results)} samples. Results saved to {output_file}")

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Run inference for SpatialRGPT model.")
    
    parser.add_argument("--model_base", type=str, default="a8cheng/SpatialRGPT-VILA1.5-8B",
                        help="Base model name or path.")
    
    parser.add_argument("--model_path", type=str, default="checkpoints/SpatialRGPT-VILA1.5-8B-SFT-SpatialWarehouse-5epochs",
                        help="Path to the LoRA checkpoint.")
    
    parser.add_argument("--model_name", type=str, default="model-lora",
                        help="Name of the model to load.")
    
    parser.add_argument("--data_path", type=str, default="datasets/PhysicalAI-Spatial-Intelligence-Warehouse/formatted_dataset/val.json",
                        help="Path to the input data file (JSON or JSONL).")
    
    parser.add_argument("--image-folder", type=str, default="datasets/PhysicalAI-Spatial-Intelligence-Warehouse/val",
                        help="Path to the image folder.")

    parser.add_argument("--output_file", type=str, default="datasets/PhysicalAI-Spatial-Intelligence-Warehouse/outputs/eval/prediction_val_baseline_final.json",
                        help="Path to save the output predictions.")
    
    args = parser.parse_args()
    main(args)