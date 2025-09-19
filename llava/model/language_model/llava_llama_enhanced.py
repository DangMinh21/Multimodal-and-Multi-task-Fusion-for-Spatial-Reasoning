import torch
import torch.nn as nn
from typing import Optional, List, Dict, Any, Union, Tuple
from collections import OrderedDict
import os
import warnings

from transformers import AutoConfig, AutoModel, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from .llava_llama import LlavaLlamaModel, LlavaLlamaConfig
from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX

from ..region_enhancer.builder import build_region_enhancer, build_region_classifier, build_region_heads

from llava.train.sequence_parallel import get_pg_manager

from transformers.utils import logging

logger = logging.get_logger(__name__)


class LlavaLlamaRegionEnhanceConfig(LlavaLlamaConfig):
    """
    The configuration class for the enhanced model. It inherits from LlavaLlamaConfig
    and adds parameters for the new modules.
    """

    # This unique model_type is crucial for Hugging Face's AutoModel registration.
    model_type = "llava_llama_enhanced"

    def __init__(
        self,
        enable_region_enhancer: bool = True,
        region_enhancer_cfg: dict = None,
        enable_region_classifier: bool = True,
        region_classifier_cfg: dict = None,
        enable_region_heads: bool = False,
        region_heads_cfg: dict = None,
        loss_weights: dict = {
            "llm": 1.0,
            "region_classifier": 1.0,
            "region_heads": 1.0,
            "type_heads": {
                "distance": 1.0,
                "left_right": 1.0,
                "multiple_choice": 1.0,
                "counting": {"buffer": 1.0, "count": 1.0},
            },
        },
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.enable_region_enhancer = enable_region_enhancer
        self.region_enhancer_cfg = region_enhancer_cfg or {}
        self.enable_region_classifier = enable_region_classifier
        self.region_classifier_cfg = region_classifier_cfg or {}
        self.enable_region_heads = enable_region_heads
        self.region_heads_cfg = region_heads_cfg or {}
        self.loss_weights = loss_weights


class LlavaLlamaRegionEnhanceModel(LlavaLlamaModel):
    """
    An enhanced version of LlavaLlamaModel that includes a Region Enhancer
    and multi-task auxiliary heads for advanced spatial reasoning.
    """

    config_class = LlavaLlamaRegionEnhanceConfig

    def __init__(self, config: LlavaLlamaRegionEnhanceConfig = None, *args, **kwargs) -> None:

        super().__init__(config, *args, **kwargs)

    def init_vlm(self, config: LlavaLlamaRegionEnhanceConfig = None, *args, **kwargs):

        print("--- Initializing Old Modules ---")
        super(LlavaLlamaModel, self).init_vlm(config, *args, **kwargs)

        print("--- Initializing Enhanced Modules ---")

        self.region_enhancer = (
            build_region_enhancer(config.region_enhancer_cfg, config) if config.enable_region_enhancer else None
        )
        self.region_classifier = (
            build_region_classifier(config.region_classifier_cfg, config) if config.enable_region_classifier else None
        )
        # self.region_heads = build_region_heads(config.region_heads_cfg, config) if config.enable_region_heads else None

        if getattr(self.config, "region_enhancer_cfg", None) is None:
            self.config.region_enhancer_cfg = self.region_enhancer_cfg.config
        if getattr(self.config, "region_classifier_cfg", None) is None:
            self.config.region_classifier_cfg = self.region_classifier_cfg.config
        # if getattr(self.config, "region_heads_cfg", None) is None:
        #     self.config.region_heads_cfg = self.region_heads_cfg.config

        # --- Define Learnable Parameters for Uncertainty Weighting ---
        # ref: https://github.com/yaringal/multi-task-learning-example/tree/master
        # 1. Get the dtype string from the config.
        # model_dtype_str = getattr(config, "model_dtype", "torch.float")
        # model_dtype = eval(model_dtype_str) if isinstance(model_dtype_str, str) else model_dtype_str

        # # # Create learnable scalar parameters with the correct dtype
        # self.log_var_llm = nn.Parameter(torch.tensor(0.0, dtype=model_dtype))
        # self.log_var_region_classifier = nn.Parameter(torch.tensor(0.0, dtype=model_dtype))

        # self.log_vars_heads = nn.ParameterDict()

        # if self.get_region_heads():
        #     for head_name in self.get_region_heads().heads.keys():
        #         if head_name == "counting":
        #             self.log_vars_heads["counting_buffer"] = nn.Parameter(torch.tensor(0.0, dtype=model_dtype))
        #             self.log_vars_heads["counting_count"] = nn.Parameter(torch.tensor(0.0, dtype=model_dtype))
        #         else:
        #             self.log_vars_heads[head_name] = nn.Parameter(torch.tensor(0.0, dtype=model_dtype))

    def get_region_enhancer(self):
        return getattr(self, "region_enhancer", None)

    def get_region_classifier(self):
        return getattr(self, "region_classifier", None)

    def get_region_heads(self):
        return getattr(self, "region_heads", None)

    def save_pretrained(self, output_dir: str, state_dict=None, **kwargs):
        """
        Overrides the base save_pretrained to correctly handle saving all custom modules
        and their configurations.
        """
        print(">>> EXECUTING CUSTOM SAVE_PRETRAINED METHOD IN ENHANCED MODEL <<<")

        # If a state_dict isn't passed, get it once for efficiency.
        if state_dict is None:
            state_dict = self.state_dict()

        if getattr(self, "tokenizer", None):
            self.tokenizer.save_pretrained(os.path.join(output_dir, "llm"))
        # Step 1: Save old module
        if self.get_llm():
            print(f"saving llm to {os.path.join(output_dir, 'llm')}")
            self.llm.config._name_or_path = os.path.join(output_dir, "llm")
            llm_state_dict = OrderedDict({k.split("llm.")[-1]: v for k, v in state_dict.items() if "llm" in k})
            self.llm.save_pretrained(os.path.join(output_dir, "llm"), state_dict=llm_state_dict)
            self.config.llm_cfg = self.llm.config

        if self.get_vision_tower():
            print(f"saving vision_tower to {os.path.join(output_dir, 'vision_tower')}")
            self.vision_tower.config._name_or_path = os.path.join(output_dir, "vision_tower")
            vision_tower_state_dict = OrderedDict(
                {k.split("vision_tower.vision_tower.")[-1]: v for k, v in state_dict.items() if "vision_tower" in k}
            )
            self.vision_tower.vision_tower.save_pretrained(
                os.path.join(output_dir, "vision_tower"),
                state_dict=vision_tower_state_dict,
            )
            self.vision_tower.image_processor.save_pretrained(os.path.join(output_dir, "vision_tower"))
            self.config.vision_tower_cfg = self.vision_tower.config
            if hasattr(self.config.vision_tower_cfg, "auto_map"):
                if "radio" not in self.get_vision_tower().__class__.__name__.lower():
                    delattr(self.config.vision_tower_cfg, "auto_map")

        if self.get_mm_projector():
            print(f"saving mm_projector to {os.path.join(output_dir, 'mm_projector')}")
            self.mm_projector.config._name_or_path = os.path.join(output_dir, "mm_projector")
            mm_projector_state_dict = OrderedDict(
                {k.split("mm_projector.")[-1]: v for k, v in state_dict.items() if "mm_projector" in k}
            )
            self.mm_projector.save_pretrained(
                os.path.join(output_dir, "mm_projector"),
                state_dict=mm_projector_state_dict,
            )
            self.config.mm_projector_cfg = self.mm_projector.config

        if self.get_region_extractor() and self.get_region_extractor().config.region_extractor_type != "duplicate":
            print(f"saving region_extractor to {os.path.join(output_dir, 'region_extractor')}")
            self.region_extractor.config._name_or_path = os.path.join(output_dir, "region_extractor")
            region_extractor_state_dict = OrderedDict(
                {k.split("region_extractor.")[-1]: v for k, v in state_dict.items() if "region_extractor" in k}
            )
            self.region_extractor.save_pretrained(
                os.path.join(output_dir, "region_extractor"),
                state_dict=region_extractor_state_dict,
            )
            self.config.region_extractor_cfg = self.region_extractor.config

        # Step 2: Save each of our NEW custom modules to their own subdirectories.
        if self.get_region_enhancer():
            enhancer_path = os.path.join(output_dir, "region_enhancer")
            print(f"Saving region_enhancer to {enhancer_path}")

            self.region_enhancer.config._name_or_path = enhancer_path

            # Filter the state dict for keys belonging to this module
            enhancer_state_dict = OrderedDict(
                {k.split("region_enhancer.")[-1]: v for k, v in state_dict.items() if "region_enhancer" in k}
            )
            self.get_region_enhancer().save_pretrained(enhancer_path, state_dict=enhancer_state_dict)
            # Update the main config object in memory with this module's config
            self.config.region_enhancer_cfg = self.region_enhancer.config

        if self.get_region_classifier():
            classifier_path = os.path.join(output_dir, "region_classifier")
            print(f"Saving region_classifier to {classifier_path}")
            self.region_classifier.config._name_or_path = classifier_path
            classifier_state_dict = OrderedDict(
                {
                    k.split("region_classifier.")[-1]: v
                    for k, v in state_dict.items()
                    if "region_classifier" in k
                }
            )
            self.get_region_classifier().save_pretrained(classifier_path, state_dict=classifier_state_dict)
            self.config.region_classifier_cfg = self.region_classifier.config

        # if self.get_region_heads():
        #     heads_path = os.path.join(output_dir, "region_heads")
        #     print(f"Saving region_heads to {heads_path}")
        #     self.region_heads.config._name_or_path = heads_path
        #     heads_state_dict = OrderedDict(
        #         {k.split("region_heads.")[-1]: v for k, v in state_dict.items() if "region_heads" in k}
        #     )
        #     self.get_region_heads().save_pretrained(heads_path, state_dict=heads_state_dict)
        #     self.config.region_heads_cfg = self.region_heads.config

        ## update and save top-level config
        if hasattr(self.config, "enable_region") and self.config.enable_region:
            self.config.enable_region = True
        else:
            self.config.enable_region = False

        if hasattr(self.config, "enable_depth") and self.config.enable_depth:
            self.config.enable_depth = True
        else:
            self.config.enable_depth = False

        self.config._name_or_path = output_dir
        self.config.architectures = [self.__class__.__name__]
        self.config.save_pretrained(output_dir)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        images: Optional[torch.FloatTensor] = None,
        masks: Optional[List[torch.FloatTensor]] = None,
        depths: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        aux_task_infos: Optional[List[Dict]] = None,  # New argument for auxiliary task labels
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        training_stage: int = 0,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        self.freezed_module_patch()  # call this to set which module train()/eval()
        # prepare input for llm
        (
            input_ids,
            position_ids,
            attention_mask,
            past_key_values,
            inputs_embeds,
            labels,
            enhanced_rgb_embeds,
            enhanced_depth_embeds,
        ) = self.prepare_inputs_labels_for_multimodal_with_enhanced_region(
            input_ids, position_ids, attention_mask, past_key_values, labels, images, masks, depths
        )

        # pass through llm
        outputs = self.llm.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        # recompute loss if training and using the auxilary heads
        # =================================================================================
        # 4. Region Classification and Auxiliary Heads Branch (Branch 2)
        # (enhanced_rgb_embeds, enhanced_depth_embeds, aux_task_infos) ---> (heads_output, heads_losses)
        # =================================================================================

        # if training, pass through Heads to compute loss for RegionClassifier & RegionHeads
        total_loss = outputs.loss
        # # For llm
        outputs.llm_loss = outputs.loss
    
        if self.training and aux_task_infos and (training_stage == 3 or training_stage == 4):
            outputs.head_losses = {}

            # ------ Region Classifier ------
            tensor_rgb_embeds = torch.cat(enhanced_rgb_embeds, dim=0)  # Tensor[total_region_in_batch, C]
            tensor_depth_embeds = torch.cat(enhanced_depth_embeds, dim=0)  # Tensor[total_region_in_batch, C]

            rgb_depth_embeds = torch.cat(
                [tensor_rgb_embeds, tensor_depth_embeds], dim=0
            )  # Tensor[2*total_region_in_batch, C]
            region_labels = torch.cat(
                [info["region_labels"] for info in aux_task_infos]
            )  # Tensor[total_region_in_batch, ]
            region_classifier_output = self.get_region_classifier()(
                rgb_depth_embeds, region_labels
            )  # [total_region_in_batch, num_class]

        #     # For region classifier
            region_classifier_loss = region_classifier_output["loss"]
            outputs.region_loss = region_classifier_output["loss"]
            
            if training_stage == 3:
                total_loss = region_classifier_loss
            elif training_stage == 4:
                total_loss = total_loss + 0.2 * region_classifier_loss

        # Override the loss for backpropagation
        outputs.loss = total_loss
        return outputs

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.FloatTensor] = None,
        images: Optional[torch.FloatTensor] = None,
        depths: Optional[torch.FloatTensor] = None,
        masks: Optional[List[torch.FloatTensor]] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        **generation_kwargs,
    ):
        if images is not None:
            (_, _, attention_mask, _, inputs_embeds, _, _, _) = self.prepare_inputs_labels_for_multimodal_with_enhanced_region(
                input_ids, None, attention_mask, None, None, images, masks, depths
            )
        else:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        inputs_embeds = inputs_embeds.to(self.dtype)
        outputs = self.llm.generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **generation_kwargs)

        return outputs

    # --- Helper Methods for the new forward pass logic ---
    def prepare_inputs_labels_for_multimodal_with_enhanced_region(
        self, input_ids, position_ids, attention_mask, past_key_values, labels, images, masks, depths
    ):
        # =================================================================================
        # 1. Initial Feature Preparation: pass through VisionEncoder + RegionExtractor
        # (images, depths, masks)  --->  (rgb_embeds, depth_embeds, image_features(global))
        # =================================================================================
        # Get features from vision tower and refinement
        hres_image_features, lres_image_features, depth_features = self._extract_vision_tower_features_and_refinement(
            images, depths
        )
        if self.config.enable_region_enhancer:

            # Get rgb_region_embeds, depth_region_embeds before rgb&depth projector to enhancement
            rgb_embeds = self.get_region_extractor().mask_pooling(
                hres_image_features, masks, return_list=True
            )  # List[Tensor[Nr, F]]
            depth_embeds = self.get_region_extractor().mask_pooling(
                depth_features, masks, return_list=True
            )  # List[Tensor[Nr, F]]
        else:
            # the get_region_extractor() include mask_pooling() and rgb&depth projector
            if self.config.enable_region and self.config.enable_depth:
                rgb_embeds, depth_embeds = self.get_region_extractor()(hres_image_features, depth_features, masks)
            elif self.config.enable_region:
                rgb_embeds, depth_embeds = self.get_region_extractor()(hres_image_features, depth_features, masks)

        # =================================================================================
        # 2. Enhance the Initial Feature: pass through RegionEnhancer
        # (initial_rgb_embeds, initial_depth_embeds, lres_image_features) ---> (enhanced_rgb_embeds, enhanced_depth_embeds)
        # =================================================================================
        if self.config.enable_region_enhancer and rgb_embeds and depth_embeds:
            # print(f">>> Enhance Region Features ...")
            enhanced_rgb_embeds, enhanced_depth_embeds = (
                self._run_enhancer_on_batch(  # # List[Tensor[Nr, C]], Nr different
                    rgb_embeds, depth_embeds, hres_image_features # lres_image_features
                )
            )
        
        # =================================================================================
        # 3. LLM Branch (Branch 1): pass thought: (mm, rgb, depth projector)---> Stiching ---> LLM ---> outputs
        # (lres_image_features, enhanced_rgb_embeds, enhanced_depth_embeds) ---> (llm_outputs)
        # =================================================================================

        # global image feature pass though mm_projector
        image_features = self.get_mm_projector()(lres_image_features).to(self.device)

        # Project the enhanced features for each sample for stitching
        if self.config.enable_region_enhancer:

            rgb_embeds = [
                self.get_region_extractor().rgb_projector(enhanced_rgb_embeds[i])
                for i in range(len(enhanced_rgb_embeds))
            ]  # List[Tensor[Nr, C]]

            depth_embeds = [
                self.get_region_extractor().depth_projector(enhanced_depth_embeds[i])
                for i in range(len(enhanced_rgb_embeds))
            ]  # List[Tensor[Nr, C]]

        # stiching
        (input_ids, position_ids, attention_mask, past_key_values, inputs_embeds, labels) = (
            self._prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                image_features,
                rgb_embeds,
                depth_embeds,
            )
        )

        return (
            input_ids,
            position_ids,
            attention_mask,
            past_key_values,
            inputs_embeds,
            labels,
            enhanced_rgb_embeds,
            enhanced_depth_embeds,
        )

    # def recompute_loss(self, outputs, aux_task_infos, enhanced_rgb_embeds, enhanced_depth_embeds):

    def _extract_vision_tower_features_and_refinement(self, images, depths):
        """Extracts features from the vision tower for both RGB & Depth and refines the features of RGB."""
        # RGB embeds
        tower_features = self.get_vision_tower()(images).to(self.device)
        hres_tower_features, lres_tower_features, depth_features = None, None, None
        if hasattr(self.config, "enable_region") and self.config.enable_region:
            # High and Low RGB embeds
            hres_tower_features, lres_tower_features = self.get_region_extractor().feature_refinement(tower_features)

            # Depth embeds
            if hasattr(self.config, "enable_depth") and self.config.enable_depth and depths is not None:
                depth_features = self.get_vision_tower()(depths).to(self.device)
        else:
            # Not enable_region, return RGB embeds
            lres_tower_features = tower_features
        return hres_tower_features, lres_tower_features, depth_features

    def _run_enhancer_on_batch(self, rgb_embeds, depth_embeds, global_features):
        """Pads region features to create a batch, runs the enhancer, and un-pads."""
        B = len(rgb_embeds)  # list[Tensor[]]
        C = rgb_embeds[0].shape[1]
        num_regions = [embed.shape[0] for embed in rgb_embeds if embed is not None]
        if not num_regions:
            return rgb_embeds, depth_embeds
        N_max = max(num_regions)

        # padding and masking
        padded_rgb = torch.zeros(B, N_max, C, dtype=rgb_embeds[0].dtype, device=self.device)  # Shape: [B, N_max, C]
        padded_depth = torch.zeros(B, N_max, C, dtype=depth_embeds[0].dtype, device=self.device)  # Shape: [B, N_max, C]
        attn_mask = torch.zeros(B, N_max, dtype=torch.bool, device=self.device)  # Shape: [B, N_max]

        for i in range(B):
            num_region = num_regions[i]
            padded_rgb[i, :num_region] = rgb_embeds[i]
            padded_depth[i, :num_region] = (
                depth_embeds[i] if depth_embeds[i] is not None else torch.zeros_like(rgb_embeds[i])
            )
            attn_mask[i, :num_region] = True

        # enhancing region features
        enhanced_features = self.region_enhancer(
            padded_rgb, padded_depth, global_features, attn_mask
        )  # [B, 2*N_max, C]
        enhanced_rgb, enhanced_depth = torch.chunk(enhanced_features, 2, dim=1)  # [B, N_max, C]

        # get truth region base on mask
        enhanced_rgb = [enhanced_rgb[i][attn_mask[i]] for i in range(B)]  # List[Tensor[Nr, C]], Nr different
        enhanced_depth = [enhanced_depth[i][attn_mask[i]] for i in range(B)]  # List[Tensor[Nr, C]], Nr different

        return enhanced_rgb, enhanced_depth

    def _prepare_inputs_labels_for_multimodal(
        self,
        input_ids,
        position_ids,
        attention_mask,
        past_key_values,
        labels,
        image_features,
        mask_embeds,
        depth_embeds,
    ):
        """This code copy from prepare_inputs_labels_for_multimodal,
        It get image_embeds, rgb_embeds, depth_embed that out of projectors (mm, rgb & depth projectors)
        to prepare the final input embeds for LLM"""

        # Handle sequence parallelism
        PROCESS_GROUP_MANAGER = get_pg_manager()
        if PROCESS_GROUP_MANAGER is None:
            sp_degree = -1
            sp_rank = -1
        else:
            sp_degree = PROCESS_GROUP_MANAGER.sp_degree
            sp_rank = PROCESS_GROUP_MANAGER.sp_rank

        vision_tower = self.get_vision_tower()

        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask
        input_ids_copy = input_ids.clone()
        # kentang-mit@: Otherwise tokenizer out of bounds. Embeddings of image tokens will not be used.
        input_ids_copy[input_ids_copy == IMAGE_TOKEN_INDEX] = 0
        input_embeds = self.llm.model.embed_tokens(input_ids_copy)

        input_ids = [
            cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)
        ]
        input_embeds_1 = [
            cur_input_embeds[cur_attention_mask]
            for cur_input_embeds, cur_attention_mask in zip(input_embeds, attention_mask)
        ]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0

        # kentang-mit@: If some part of the model is executed in the loop, the the loop length needs to be a constant.
        for batch_idx, cur_input_ids in enumerate(input_ids):
            cur_input_ids = input_ids[batch_idx]
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            if num_images == 0:
                cur_image_features = image_features[0]
                cur_input_embeds_1 = input_embeds_1[batch_idx]
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                # kenang-mit@: we do not have placeholdr image for text-only data now.
                continue

            cur_input_embeds = input_embeds_1[batch_idx]
            image_token_indices = (
                [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            )

            if hasattr(self.config, "enable_region") and self.config.enable_region:
                pos_mask = cur_input_ids == vision_tower.config.llm_mask_token_id
                num_mask = pos_mask.sum().item()
                # we pad the mask from num_batch to num_images, use cur_image_idx instead of batch_idx
                mask_embed = mask_embeds[cur_image_idx]

                if mask_embed is None and num_mask > 0:
                    print("Error: mask embed is None, but the num of <mask> is not 0!!!")

                if mask_embed is not None:
                    mask_embed = mask_embed[:num_mask]
                    zeros_embeds = torch.zeros_like(cur_input_embeds)
                    zeros_embeds[pos_mask] = mask_embed.to(device=zeros_embeds.device, dtype=zeros_embeds.dtype)
                    cur_input_embeds = (
                        cur_input_embeds * (~pos_mask).to(cur_input_embeds.dtype).unsqueeze(-1) + zeros_embeds
                    )

            if hasattr(self.config, "enable_depth") and self.config.enable_depth and depth_embeds is not None:
                pos_depth = cur_input_ids == vision_tower.config.llm_depth_token_id
                num_depth = pos_depth.sum().item()
                depth_embed = depth_embeds[cur_image_idx]

                if depth_embed is None and num_depth > 0:
                    print("Error: depth embed is None, but the num of <depth> is not 0!!!")

                if depth_embed is not None:
                    depth_embed = depth_embed[:num_depth]
                    zeros_embeds = torch.zeros_like(cur_input_embeds)
                    zeros_embeds[pos_depth] = depth_embed.to(device=zeros_embeds.device, dtype=zeros_embeds.dtype)
                    cur_input_embeds = (
                        cur_input_embeds * (~pos_depth).to(cur_input_embeds.dtype).unsqueeze(-1) + zeros_embeds
                    )

            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            cur_input_embeds_no_im = []
            for i in range(len(image_token_indices) - 1):
                if sp_degree > 1 and i == 0 and sp_rank != 0:  # Handle sequence parallelism
                    cur_input_ids_noim.append(cur_input_ids[0:0])
                    cur_labels_noim.append(cur_labels[0:0])
                    cur_input_embeds_no_im.append(cur_input_embeds[0:0])
                    continue
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i] + 1 : image_token_indices[i + 1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i] + 1 : image_token_indices[i + 1]])
                cur_input_embeds_no_im.append(cur_input_embeds[image_token_indices[i] + 1 : image_token_indices[i + 1]])

            cur_new_input_embeds = []
            cur_new_labels = []
            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_images:
                    cur_image_features = image_features[cur_image_idx]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(
                        torch.full(
                            (cur_image_features.shape[0],),
                            IGNORE_INDEX,
                            device=cur_labels.device,
                            dtype=cur_labels.dtype,
                        )
                    )

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.llm.config, "tokenizer_model_max_length", None)
        if tokenizer_model_max_length is not None:
            if any(len(x) > tokenizer_model_max_length for x in new_input_embeds):
                warnings.warn("Inputs truncated!")
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]
        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        # max_len = tokenizer_model_max_length
        # print("Warning: using max_len as tokenizer_model_max_length")
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full(
            (batch_size, max_len),
            IGNORE_INDEX,
            dtype=new_labels[0].dtype,
            device=new_labels[0].device,
        )
        attention_mask = torch.zeros(
            (batch_size, max_len),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.llm.config, "tokenizer_padding_side", "right") == "left":
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                            cur_new_embed,
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(
                        0, cur_len, dtype=position_ids.dtype, device=position_ids.device
                    )
            else:
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            cur_new_embed,
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(
                        0, cur_len, dtype=position_ids.dtype, device=position_ids.device
                    )

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        # if sp_degree > 1:  # Handle sequence parallelism
        #     if sp_rank not in self.global_seq_len:
        #         self.global_seq_len[sp_rank] = position_ids.shape[-1]
        #     else:
        #         assert self.global_seq_len[sp_rank] == position_ids.shape[-1]

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        # We will not use packing here when sequence parallelism is enabled.
        if PROCESS_GROUP_MANAGER is not None:
            return (
                None,
                _position_ids,
                attention_mask,
                past_key_values,
                new_input_embeds,
                new_labels,
            )

        return (
            None,
            position_ids,
            attention_mask,
            past_key_values,
            new_input_embeds,
            new_labels,
        )


AutoConfig.register("llava_llama_enhanced", LlavaLlamaRegionEnhanceConfig)
AutoModel.register(LlavaLlamaRegionEnhanceConfig, LlavaLlamaRegionEnhanceModel)
