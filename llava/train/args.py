# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import transformers


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default=None)
    image_aspect_ratio: Optional[str] = "resize"
    data_mixture: str = "llava_1_5_mm_align"
    eval_data_mixture: str = None
    vflan_no_system_prompt: bool = False
    downsample_video: bool = False

    # for video training
    num_video_frames: int = 8
    fps: float = 0.0  # 0.0 means we do not use fps at all. Always sample the same number of frames.


@dataclass
class ModelArguments:
    version: Optional[str] = field(default="v0")
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    vision_tower: Optional[str] = field(default="google/siglip-so400m-patch14-384")
    mm_projector: Optional[str] = field(default="mlp2x_gelu")
    region_extractor: Optional[str] = field(default="regiongpt")
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_vision_select_layer: Optional[int] = field(default=-1)  # default to the last layer
    mm_vision_select_feature: Optional[str] = field(default="patch")
    vision_resolution: Optional[int] = field(default=-1)
    interpolate_mode: Optional[str] = field(default="linear")
    drop_path_rate: Optional[float] = field(default=0.0)
    mlp_path: Optional[str] = field(default=None)
    s2: bool = field(default=False)
    s2_scales: Optional[str] = field(default="336,672,1008")
    s2_max_split_size: int = field(default=336)

    # SpatialRGPT / RegionGPT
    enable_region: bool = field(default=True)
    enable_depth: bool = field(default=True)
    model_class: str = field(default="")

    # Config RegionEnhancer
    enable_region_enhancer: bool = field(default=True, metadata={"help": "Whether to use region enhancer"})
    region_enhancer_cfg: dict = field(
        default_factory=lambda: {
            "dim": 1152,
            "num_heads": 8,
            "num_transformer_layers": 2,
            "num_cross_attn_layers": 1,
            "dropout": 0.1,
            "activation": "gelu",
            "bias": True
        },
        metadata={"help": "Configuration for region enhancer"},
    )
    # Config RegionClassifier
    enable_region_classifier: bool = field(default=True, metadata={"help": "Whether to use region classifier"})
    region_classifier_cfg: dict = field(
        default_factory=lambda: {"in_features": 1152, "num_classes": 4, "hidden_dims": [512, 256], "dropout": 0.1},
        metadata={"help": "Configuration for region classifier"},
    )

    # Config Regionheads
    enable_region_heads: bool = field(default=False, metadata={"help": "Whether to use region head"})
    region_heads_cfg: dict[dict] = field(
        default_factory=lambda: {
            "distance": {"enabled": True, "distance_cfg": {"in_features": 1152, "hidden_dim": [512, 256], "dropout": 0.1}},
            "left_right": {"enabled": True, "left_right_cfg": {"in_features": 1152, "hidden_dim": [512, 256], "dropout": 0.1}},
            "multiple_choice": {
                "enabled": True,
                "multiple_choice_cfg": {
                    "in_features": 1152,
                    "hidden_dims": [512, 256],
                    "dropout": 0.1,
                    "fusion_type": "mean",
                },
            },
            "counting": {
                "enabled": True,
                "counting_cfg": {
                    "in_features": 1152,
                    "buffer_fc_dims": [512, 256],
                    "count_fc_dims": [512, 256],
                    "buffer_loss_weight": 1,
                    "count_loss_weight": 1,
                    "dropout": 0.1,
                },
            },
        },
        metadata={"help": "Configuration for region heads"},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    tune_vision_tower: bool = field(default=False)
    tune_language_model: bool = field(default=False)
    tune_mm_projector: bool = field(default=False)
    tune_region_extractor: bool = field(default=False)

    # Region Enhancer
    tune_region_enhancer: bool = field(default=False)
    tune_region_classifier: bool = field(default=False)
    tune_region_heads: bool = field(default=False)
    
    training_stage: int = field(
        default=0,
        metadata={"help": "The current training stage (1-4) to configure model freezing and loss calculation."}
    )
    
    loss_weights: dict = field(
        default_factory=lambda: {
            "llm": 1.0,
            "region_classifier": 0.2,
            "region_heads": 1.0,
            "type_heads": {
                "distance": 0.2,
                "left_right": 0.2,
                "multiple_choice": 0.2,
                "counting": {
                    "buffer": 0.2,
                    "count": 0.2
                    },
            },
        },
        metadata={"help": "Configuration for loss weights"},
    )
    # ----------------
    model_dtype: str = field(default="torch.bfloat16")
    model_max_length: int = field(
        default=512,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."},
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."},
    )
    bits: int = field(default=16, metadata={"help": "How many bits to use."})
    # lora-related
    lora_enable: bool = False
    use_dora: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    lora_llm: bool = False
    lora_vt: bool = False
    lora_enhancer: bool = False
    dpo: bool = False
    dpo_beta: float = field(default=0.1)
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
    total_time_limit: int = field(default=-1, metadata={"help": "Timeout limit for this job (in minutes)."})
    pre_terminate_time: int = field(
        default=10,
        metadata={"help": "Time to terminate the task inadvance (minutes), saveing checkpoints needs time."},
    )
    seq_parallel_size: int = field(
        default=-1,
        metadata={"help": "The degree of sequence parallelism (SP). SP is disabled by default (value: -1). "},
    )
    seq_parallel_ring_size: int = field(
        default=-1,
        metadata={
            "help": "The communication process group size using optimized Ring Attention approach in SP, where `seq_parallel_size` = `seq_parallel_ring_size` x `seq_parallel_ulysses_size` (determined by other two terms). Ring Attention approach is disabled by default in SP. This setting is adjustable only when `seq_parallel_size` > 1."
        },
    )
