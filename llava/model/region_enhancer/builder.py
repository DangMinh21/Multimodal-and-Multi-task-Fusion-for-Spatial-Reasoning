import os
import torch
from transformers import PretrainedConfig, PreTrainedModel

from .region_transformer import (
    RegionFeatureExtractor,
    RegionFeatureExtractorConfig
)
from .region_heads import (
    RegionClassifier, RegionClassifierConfig,
    RegionHeads, RegionHeadsConfig 
)

def build_region_enhancer(enhancer_cfg: dict, main_config: PretrainedConfig) -> PreTrainedModel:
    """
    Builds the RegionEnhancer module.
    Args:
        enhancer_cfg (dict): The specific configuration dictionary for the enhancer.
        main_config (PretrainedConfig): The main model's configuration, used for resume_path and dtype.

    Returns:
        An instance of RegionFeatureExtractor.
    """
    # Determine the root path correctly by checking _name_or_path first,
    # which is standard for loaded models.
    if hasattr(main_config, "_name_or_path") and main_config._name_or_path:
        if "phase2" in main_config._name_or_path:
            root_path = main_config.base_model_path_for_merging
        else: 
            root_path = main_config._name_or_path
        
    else:
        root_path = getattr(main_config, 'resume_path', None)
    print(f">>> Try load Region Enancer from root path: {root_path}")
    enhancer_path = os.path.join(root_path, "region_enhancer") if root_path else None
    
    # --- Load from Checkpoint if it exists ---
    if os.path.exists(enhancer_path):
    # if enhancer_path and os.path.exists(enhancer_path):
        print(f"Load region_enhancer from {enhancer_path}")
    
        return RegionFeatureExtractor.from_pretrained(
            enhancer_path,
            torch_dtype=eval(main_config.model_dtype)
        )
    # --- Build from Scratch ---
    else:
        print("Building Region Enhancer from scratch.")
        config = RegionFeatureExtractorConfig(**enhancer_cfg)
        model = RegionFeatureExtractor(config)
        return model.to(eval(main_config.model_dtype))

def build_region_classifier(classifier_cfg: dict, main_config: PretrainedConfig) -> PreTrainedModel:
    """
    Builds the RegionClassifier module.

    Args:
        classifier_cfg (dict): The specific configuration dictionary for the classifier.
        main_config (PretrainedConfig): The main model's configuration.

    Returns:
        An instance of RegionClassifier.
    """
    if hasattr(main_config, "_name_or_path") and main_config._name_or_path:
        if "phase2" in main_config._name_or_path:
            root_path = main_config.base_model_path_for_merging
        else: 
            root_path = main_config._name_or_path
    else:
        root_path = getattr(main_config, 'resume_path', None)

    classifier_path = os.path.join(root_path, "region_classifier") if root_path else None
    
    if os.path.exists(classifier_path):
        print(f"Load region_classifier from {classifier_path}")
        
        return RegionClassifier.from_pretrained(
            classifier_path,
            torch_dtype=eval(main_config.model_dtype)
        )
    else:
        print("Building Region Classifier from scratch.")
        config = RegionClassifierConfig(**classifier_cfg)
        model = RegionClassifier(config)
        return model.to(eval(main_config.model_dtype))

def build_region_heads(region_heads_cfg: dict, main_config: PretrainedConfig) -> PreTrainedModel:
    """
    Builds the RegionHeads container module.
    Args:
        main_config (PretrainedConfig): The main model's configuration object,
                                        which contains `region_heads_cfg`.

    Returns:
        An instance of RegionHeads.
    """
    if hasattr(main_config, "_name_or_path") and main_config._name_or_path:
        if "phase2" in main_config._name_or_path:
            root_path = main_config.base_model_path_for_merging
        else: 
            root_path = main_config._name_or_path
    else:
        root_path = getattr(main_config, 'resume_path', None)
    root_path = "checkpoints/SpatialRGPT-VILA1.5-8B-phase3-distance-head" #-----
    
    region_heads_path = os.path.join(root_path, "region_heads") if root_path else None
    
    if os.path.exists(region_heads_path):
        print(f"Load RegionHeads from {region_heads_path}")
        return RegionHeads.from_pretrained(
            region_heads_path,
            torch_dtype=eval(main_config.model_dtype)
        )
    else: 
        print("Building Region Heads from scratch.")
        config = RegionHeadsConfig(**region_heads_cfg)
        model = RegionHeads(config)
        return model.to(eval(main_config.model_dtype))
