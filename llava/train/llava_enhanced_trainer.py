from typing import Dict

from .llava_trainer import LLaVATrainer

from transformers.trainer_pt_utils import get_parameter_names
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
# from transformers.utils import logging

# logger = logging.get_logger(__name__)

class LLaVAEnhancedTrainer(LLaVATrainer):
    """
    A custom trainer that inherits from LLaVATrainer to handle and log
    multiple auxiliary losses from the LlavaLlamaRegionEnhanceModel.
    """

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        The outputs of model contain RegionClassifier loss and All Heads losses along with total loss,
        This function will log all losses
        """
        inputs["training_stage"] = self.args.training_stage
        
        outputs = model(**inputs)

        total_loss = outputs.loss

        # --- Logging Logic ---
        # Create a dictionary to hold the logs.
        logs: Dict[str, float] = {}

        # Log the main LLM loss if it exists on the output object.
        if hasattr(outputs, "llm_loss"):
            logs["llm_loss"] = outputs.llm_loss.detach().item()
            
        # Log the region classifier loss
        if hasattr(outputs, "region_loss"):
            logs["region_loss"] = outputs.region_loss.detach().item()
                    
        # Log all auxiliary losses if they exist.
        # if hasattr(outputs, "head_losses") and outputs.head_losses:
        #     for loss_name, loss_value in outputs.head_losses.items():
        #         if loss_value is not None and loss_value.numel()> 0:
        #             logs[f"{loss_name}_loss"] = loss_value.detach().item()
        
        # Only log on the main process to avoid spam.
        if self.state.is_local_process_zero:
            self.log(logs)

        return (total_loss, outputs) if return_outputs else total_loss
    

    def create_optimizer(self):
        """
        Overrides the default optimizer creation to correctly handle a hybrid training
        setup with PEFT (LoRA), fully-trained custom modules, and learnable loss weights.
        This version carefully partitions parameters to avoid duplicates.
        """
        if self.optimizer is None:
            # 1. Get a single list of all unique trainable parameters from the model.
            trainable_params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
            print(f"Found {len(trainable_params)} total trainable parameters.")

            # 2. Partition the parameters into groups based on their names.
            decay_parameters = get_parameter_names(self.model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]

            projector_parameters = {n for n, p in trainable_params.items() if "mm_projector" in n}
            log_var_parameters = {n for n, p in trainable_params.items() if "log_var" in n}

            # Create the final grouped list for the optimizer
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in trainable_params.items() 
                        if (n in decay_parameters and n not in projector_parameters and n not in log_var_parameters)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in trainable_params.items() 
                        if (n not in decay_parameters and n not in projector_parameters and n not in log_var_parameters)
                    ],
                    "weight_decay": 0.0,
                },
                {
                    "params": [p for n, p in trainable_params.items() if n in projector_parameters],
                    "lr": self.args.mm_projector_lr if self.args.mm_projector_lr else self.args.learning_rate,
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [p for n, p in trainable_params.items() if n in log_var_parameters],
                    "weight_decay": 0.0, # No weight decay on log_var parameters
                },
            ]

            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        return self.optimizer