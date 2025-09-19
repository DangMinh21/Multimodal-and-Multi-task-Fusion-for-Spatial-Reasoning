import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Union, Optional, Tuple, Dict, Any
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedModel, PretrainedConfig


class RegionClassifierConfig(PretrainedConfig):
    model_type = "region_classifier"

    def __init__(self, in_features=1152, n_classes=4, hidden_dims=[512, 256], dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.in_features = in_features
        self.n_classes = n_classes
        self.hidden_dims = hidden_dims
        self.dropout = dropout


class RegionClassifier(PreTrainedModel):
    config_class = RegionClassifierConfig

    def __init__(self, config: RegionClassifierConfig):
        """
        Region classifier for classifying regions into different types.

        Args:
            infeatures: Input feature dimension
            nclasses: Number of region classes
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
        """

        super().__init__(config)

        # Build MLP layers
        layers = []
        prev_dim = config.in_features

        for hidden_dim in config.hidden_dims:
            layers.extend(
                [nn.Linear(prev_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(config.dropout)]
            )
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, config.n_classes))

        self.mlp = nn.Sequential(*layers)
        self.region_classcifier_loss = RegionClassifierLoss()

    def _fuse_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fuse RGB and depth features by taking mean.

        Args:
            x: Tensor of shape (2*Nr, F)

        Returns:
            Fused features of shape (Nr, F)
        """
        # Split into RGB and depth features
        Nr = x.shape[0] // 2
        frgb = x[:Nr]  # (Nr, F)
        fdepth = x[Nr:]  # (Nr, F)

        # Fuse by taking mean
        fused = (frgb + fdepth) / 2  # (Nr, F)
        return fused

    def _process_batch(self, x_list: List[torch.Tensor]) -> Tuple[torch.Tensor, List[int]]:
        """
        Process a batch of tensors by concatenating them and keeping track of image indices.

        Args:
            x_list: List of B tensors, each of shape (2*Nr, F)

        Returns:
            Tuple of:
            - Concatenated features of shape (N, F) where N is total number of regions
            - List of image indices for each region
        """
        # Handle empty batch
        if not x_list:
            return torch.empty(0, self.infeatures), []

        # Validate input shapes
        for i, x in enumerate(x_list):
            assert x.dim() == 2, f"Expected 2D tensor for image {i}, got {x.dim()}D"
            assert x.shape[0] % 2 == 0, f"First dimension must be even for image {i}, got {x.shape[0]}"

        # Create image indices for each region
        image_indices = []
        for i, x in enumerate(x_list):
            Nr = x.shape[0] // 2
            image_indices.extend([i] * Nr)

        # Concatenate all features
        fused_features = []
        for x in x_list:
            fused = self._fuse_features(x)
            fused_features.append(fused)

        # Stack all fused features
        all_features = torch.cat(fused_features, dim=0)  # (N, F)

        return all_features, image_indices

    def forward(self, x: Union[torch.Tensor, List[torch.Tensor]], labels: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Either a tensor of shape (2*Nr, F) or a list of B tensors, each of shape (2*Nr, F)
               where Nr is number of regions, F is feature dimension

        Returns:
            Tensor of shape (N, nclasses) where N is total number of regions across all images
        """
        if isinstance(x, list):
            # Process batch
            all_features, _ = self._process_batch(x)

            # Handle empty batch
            if all_features.shape[0] == 0:
                return torch.empty(0, self.nclasses)

        else:
            # Process single tensor
            assert x.dim() == 2, f"Expected 2D tensor, got {x.dim()}D"
            assert x.shape[0] % 2 == 0, f"First dimension must be even, got {x.shape[0]}"
            all_features = self._fuse_features(x)

        # Apply MLP
        logits = self.mlp(all_features)
        loss = self.region_classcifier_loss(logits, labels)

        return {"logits": logits, "loss": loss}

    @staticmethod
    def split_by_image(logits: torch.Tensor, num_regions_per_image: List[int]) -> List[torch.Tensor]:
        """
        Split logits tensor into list of tensors, one per image.

        Args:
            logits: Tensor of shape (N, nclasses) where N is total number of regions
            num_regions_per_image: List of number of regions for each image

        Returns:
            List of tensors, each of shape (Nr, nclasses) where Nr is number of regions in that image
        """
        # Handle empty case
        if logits.shape[0] == 0:
            return []

        assert logits.dim() == 2, f"Expected 2D tensor, got {logits.dim()}D"
        assert (
            sum(num_regions_per_image) == logits.shape[0]
        ), f"Sum of regions per image ({sum(num_regions_per_image)}) must match logits shape ({logits.shape[0]})"

        # Split logits into per-image tensors
        start_idx = 0
        outputs = []
        for Nr in num_regions_per_image:
            image_logits = logits[start_idx : start_idx + Nr]
            outputs.append(image_logits)
            start_idx += Nr

        return outputs


class RegionClassifierLoss(nn.Module):
    def __init__(self, reduction: str = "mean"):
        """
        Loss function for RegionClassifier using CrossEntropy.

        Args:
            reduction: How to reduce the loss ('none', 'mean', or 'sum')
        """
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(reduction=reduction)

    def forward(
        self,
        logits: Union[torch.Tensor, List[torch.Tensor]],
        targets: Union[torch.Tensor, List[torch.Tensor]],
        num_regions_per_image: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """
        Compute loss between predictions and targets.

        Args:
            logits: Either a tensor of shape (N, nclasses) or a list of B tensors
                   where N is total number of regions across all images
            targets: Either a tensor of shape (N,) or a list of B tensors
                    containing class indices for each region
            num_regions_per_image: Optional list of number of regions for each image.
                                 Required only if logits is a single tensor and targets is a list.

        Returns:
            Loss value
        """
        if isinstance(logits, list):
            # Handle list of tensors
            assert isinstance(targets, list), "If logits is a list, targets must also be a list"
            assert len(logits) == len(targets), "Number of logits and targets must match"

            # Concatenate all logits and targets
            all_logits = torch.cat(logits, dim=0)
            all_targets = torch.cat(targets, dim=0)

        else:
            # Handle single tensor
            if isinstance(targets, list):
                # If targets is a list but logits is a tensor, we need num_regions_per_image
                assert (
                    num_regions_per_image is not None
                ), "num_regions_per_image is required when logits is a single tensor but targets is a list"
                all_logits = logits
                all_targets = torch.cat(targets, dim=0)
            else:
                # Both logits and targets are tensors
                all_logits = logits
                all_targets = targets

        # Compute loss
        return self.criterion(all_logits, all_targets)


class DistanceHeadConfig(PretrainedConfig):
    model_type = "distance_head"

    def __init__(self, in_features=1152, hidden_dim=[512, 256], dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.dropout = dropout


class DistanceHead(PreTrainedModel):
    config_class = DistanceHeadConfig

    def __init__(self, config: DistanceHeadConfig):
        """
        Head for predicting distances between regions.

        Args:
            infeatures: Input feature dimension
            hidden_dim: Hidden layer dimension
            dropout: Dropout rate
        """
        super().__init__(config)
        
        # Feature fusion dimension (4x input dim due to concatenation)
        layers = []
        prev_dim = config.in_features * 4
        
        for hidden_dim in config.hidden_dim:
            layers.extend(
                [nn.Linear(prev_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(config.dropout)]
            )
            prev_dim = hidden_dim
            
        # output layer
        layers.append(nn.Linear(prev_dim, 1))  # Output single distance value
        self.mlp = nn.Sequential(*layers)
        
        # fused_dim = config.in_features * 4
        
        # MLP for distance prediction
        # self.mlp = nn.Sequential(
        #     nn.Linear(fused_dim, config.hidden_dim),
        #     nn.GELU(),
        #     nn.Dropout(config.dropout),
        #     nn.Linear(config.hidden_dim, 1),
        # )
        
        # Loss function for distance regression
        self.distance_loss = nn.MSELoss()  # Loss for regression

    def _fuse_features(self, rgb_features: torch.Tensor, depth_features: torch.Tensor) -> torch.Tensor:
        """
        Fuse RGB and depth features for a pair of regions.

        Args:
            rgb_features: RGB features of shape (2, F)
            depth_features: Depth features of shape (2, F)

        Returns:
            Fused features of shape (4*F,)
        """
        # Take mean of RGB and depth features
        fused = (rgb_features + depth_features) / 2  # (2, F)

        # Split into individual region features
        f1, f2 = fused[0], fused[1]  # each (F,)

        # Create combined feature vector
        combined = torch.cat([f1, f2, f1 - f2, f1 * f2])  # (F,)  # (F,)  # (F,)  # (F,)  # (4*F,)

        return combined

    def _process_batch(self, features_list: List[Tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """
        Process a batch of region pairs.

        Args:
            features_list: List of B tuples, each containing (rgb_features, depth_features)
                          where each tensor has shape (2, F)

        Returns:
            Combined features of shape (B, 4*F)
        """
        # Handle empty batch
        if not features_list:
            return torch.empty(0, self.config.in_features * 4)

        # Process each pair
        fused_features = []
        for rgb_features, depth_features in features_list:
            fused = self._fuse_features(rgb_features, depth_features)
            fused_features.append(fused)

        # Stack all features
        return torch.stack(fused_features)  # (B, 4*F)

    def forward(
        self,
        x: Union[Tuple[torch.Tensor, torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]],
        distance_targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Either a tuple of (rgb_features, depth_features) each of shape (2, F),
               or a list of B such tuples

        Returns:
            Either a scalar tensor for single pair, or a tensor of shape (B,) for batch
        """

        if isinstance(x, list):
            # Process batch
            features = self._process_batch(x)

            # Handle empty batch
            if features.shape[0] == 0:
                return torch.empty(0)

        else:
            # Process single pair
            rgb_features, depth_features = x
            features = self._fuse_features(rgb_features, depth_features)  # (4*F,)
            features = features.unsqueeze(0)  # (1, 4*F)

        # Predict distance
        distances = self.mlp(features)  # (B, 1) or (1, 1)
        distances = distances.squeeze(-1)  # (B,) or (1,)

        # For single pair, return scalar
        if not isinstance(x, list):
            distances = distances.squeeze(0)  # scalar

        loss = self.distance_loss(distances, distance_targets)

        return {"logits": distances, "loss": loss}


class DistanceHeadLoss(nn.Module):
    def __init__(self, reduction: str = "mean"):
        """
        Loss function for DistanceHead using MSE.

        Args:
            reduction: How to reduce the loss ('none', 'mean', or 'sum')
        """
        super().__init__()
        self.criterion = nn.MSELoss(reduction=reduction)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute loss between predictions and targets.

        Args:
            predictions: Either a scalar tensor or a tensor of shape (B,)
            targets: Either a scalar tensor or a tensor of shape (B,)

        Returns:
            Loss value
        """
        # Ensure predictions and targets have the same shape
        if predictions.shape != targets.shape:
            raise RuntimeError(f"Predictions shape {predictions.shape} does not match targets shape {targets.shape}")

        return self.criterion(predictions, targets)


class LeftRightHeadConfig(PretrainedConfig):
    model_type = "left_right_head"

    def __init__(self, in_features=1152, hidden_dim=256, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.dropout = dropout


class LeftRightHead(PreTrainedModel):
    config_class = LeftRightHeadConfig

    def __init__(self, config: LeftRightHeadConfig):
        """
        Head for predicting left-right relationship between regions.

        Args:
            infeatures: Input feature dimension
            hidden_dim: Hidden layer dimension
            dropout: Dropout rate
        """
        super().__init__(config)

        # Feature fusion dimension (4x input dim due to concatenation)
        # fused_dim = config.in_features * 4

        # # MLP for left-right prediction
        # self.mlp = nn.Sequential(
        #     nn.Linear(fused_dim, config.hidden_dim),
        #     nn.GELU(),
        #     nn.Dropout(config.dropout),
        #     nn.Linear(config.hidden_dim, 2),  # 2 classes: LEFT, RIGHT
        # )
        layers = []
        prev_dim = config.in_features * 4
        
        for hidden_dim in config.hidden_dim:
            layers.extend(
                [nn.Linear(prev_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(config.dropout)]
            )
            prev_dim = hidden_dim
            
        # output layer
        layers.append(nn.Linear(prev_dim, 2))  # Output two classes: LEFT, RIGHT
        self.mlp = nn.Sequential(*layers)
        
        self.left_right_loss = nn.CrossEntropyLoss()  # Loss for classification

    def _fuse_features(self, rgb_features: torch.Tensor, depth_features: torch.Tensor) -> torch.Tensor:
        """
        Fuse RGB and depth features for a pair of regions.

        Args:
            rgb_features: RGB features of shape (2, F)
            depth_features: Depth features of shape (2, F)

        Returns:
            Fused features of shape (4*F,)
        """
        # Take mean of RGB and depth features
        fused = (rgb_features + depth_features) / 2  # (2, F)

        # Split into individual region features
        f1, f2 = fused[0], fused[1]  # each (F,)

        # Create combined feature vector
        combined = torch.cat([f1, f2, f1 - f2, f1 * f2])  # (F,)  # (F,)  # (F,)  # (F,)  # (4*F,)

        return combined

    def _process_batch(self, features_list: List[Tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """
        Process a batch of region pairs.

        Args:
            features_list: List of B tuples, each containing (rgb_features, depth_features)
                          where each tensor has shape (2, F)

        Returns:
            Combined features of shape (B, 4*F)
        """
        # Handle empty batch
        if not features_list:
            return torch.empty(0, self.infeatures * 4)

        # Process each pair
        fused_features = []
        for rgb_features, depth_features in features_list:
            fused = self._fuse_features(rgb_features, depth_features)
            fused_features.append(fused)

        # Stack all features
        return torch.stack(fused_features)  # (B, 4*F)

    def forward(
        self,
        x: Union[Tuple[torch.Tensor, torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]],
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Either a tuple of (rgb_features, depth_features) each of shape (2, F),
               or a list of B such tuples

        Returns:
            Either a tensor of shape (2,) for single pair, or a tensor of shape (B, 2) for batch
        """
        if isinstance(x, list):
            # Process batch
            features = self._process_batch(x)

            # Handle empty batch
            if features.shape[0] == 0:
                return torch.empty(0, 2)

        else:
            # Process single pair
            rgb_features, depth_features = x
            features = self._fuse_features(rgb_features, depth_features)
            features = features.unsqueeze(0)  # (1, 4*F)

        # Predict left-right relationship
        logits = self.mlp(features)  # (B, 2) or (1, 2)

        # For single pair, remove batch dimension
        if not isinstance(x, list):
            logits = logits.squeeze(0)  # (2,)

        loss = self.left_right_loss(logits, labels)

        return {"logits": logits, "loss": loss}


class LeftRightHeadLoss(nn.Module):
    def __init__(self, reduction: str = "mean"):
        """
        Loss function for LeftRightHead using CrossEntropy.

        Args:
            reduction: How to reduce the loss ('none', 'mean', or 'sum')
        """
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(reduction=reduction)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute loss between predictions and targets.

        Args:
            logits: Either a tensor of shape (2,) for single pair,
                   or a tensor of shape (B, 2) for batch
            targets: Either a scalar tensor (0 or 1) for single pair,
                    or a tensor of shape (B,) for batch

        Returns:
            Loss value
        """
        # Ensure logits and targets have correct shapes
        if logits.dim() == 1:  # single pair
            if targets.dim() != 0:
                raise RuntimeError(f"For single pair, targets should be scalar, got shape {targets.shape}")
            logits = logits.unsqueeze(0)  # (1, 2)
            targets = targets.unsqueeze(0)  # (1,)
        else:  # batch
            if logits.shape[0] != targets.shape[0]:
                raise RuntimeError(f"Batch size mismatch: logits {logits.shape[0]} vs targets {targets.shape[0]}")

        return self.criterion(logits, targets)


class MultipleChoiceHeadConfig(PretrainedConfig):
    model_type = "multiple_choice_head"

    def __init__(self, in_features=1152, hidden_dims=[512, 256], dropout=0.1, fusion_type="mean", max_regions=20, **kwargs):
        super().__init__(**kwargs)
        self.in_features = in_features
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.fusion_type = fusion_type
        self.max_regions: int = max_regions

class MultipleChoiceHead(PreTrainedModel):
    config_class = MultipleChoiceHeadConfig

    def __init__(self, config: MultipleChoiceHeadConfig):
        """
        Head for multiple choice prediction.

        Args:
            in_features: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
            fusion_type: How to fuse RGB and depth features ('mean' or 'concat')
        """
        super().__init__(config)

        # Feature fusion dimension
        if config.fusion_type == "mean":
            fused_dim = config.in_features
        else:  # concat
            fused_dim = config.in_features * 2

        # Build MLP layers
        layers = []
        prev_dim = fused_dim

        for hidden_dim in config.hidden_dims:
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.GELU(), nn.Dropout(config.dropout)])
            prev_dim = hidden_dim

        # Output layer (single value per region)
        layers.append(nn.Linear(prev_dim, self.config.max_regions))

        self.mlp = nn.Sequential(*layers)

        self.multiple_choice_loss = nn.CrossEntropyLoss()  

    def _pad_features(self, region_features: List[Tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """Pad region features to fixed size.
        
        Args:
            region_features: List of B_c tuples, each tuple contains:
                - rgb_feats: (N_i, D)
                - depth_feats: (N_i, D)
                
        Returns:
            padded_feats: (B_c, max_regions, D) padded features
        """
        batch_size = len(region_features)
        padded_feats = torch.zeros(batch_size, self.config.max_regions, self.config.in_features, 
                                 device=region_features[0][0].device,
                                 dtype=region_features[0][0].dtype)
        
        for i, (rgb_feats, depth_feats) in enumerate(region_features):
            n_buffers = len(rgb_feats)
            # Fuse features
            fused = 0.5 * rgb_feats + 0.5 * depth_feats  # (N_i, D)
            
            # Pad or truncate to max_buffers
            if n_buffers <= self.config.max_regions:
                padded_feats[i, :n_buffers] = fused
            else:
                padded_feats[i] = fused[:self.config.max_regions]
                
        return padded_feats

    def forward(
        self,
        x: List[Tuple[torch.Tensor, torch.Tensor]],
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Forward pass for binary classification on each region.

        Args:
            x: A list of B tuples, each containing (rgb_features, depth_features)
            labels: A 1D LongTensor of shape (B,) containing the index of the correct region for each sample.
        """
        batch_size = len(x)
        padded_feats = self._pad_features(x)
        
        batch_size, max_regions, feat_dim = padded_feats.shape
        flattened_feats = padded_feats.view(-1, feat_dim)  
        
        region_logits = self.mlp(flattened_feats) 
        region_logits = region_logits.view(batch_size, max_regions, max_regions) 

        outputs = {"logits": region_logits}

        if labels is not None:
            region_targets = torch.zeros(batch_size, max_regions, dtype=torch.long, device=region_logits.device)

            for i, label in enumerate(labels):
                if label < self.config.max_regions:
                    region_targets[i, label] = 1

            loss = self.multiple_choice_loss(
                region_logits.view(-1, max_regions), 
                region_targets.view(-1)  
            )
            outputs["loss"] = loss

        return outputs


class MultipleChoiceHeadLoss(nn.Module):
    def __init__(self, reduction: str = "mean"):
        """
        Loss function for MultipleChoiceHead using CrossEntropy.

        Args:
            reduction: How to reduce the loss ('none', 'mean', or 'sum')
        """
        super().__init__()
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute loss between predictions and targets.

        Args:
            logits: Either a tensor of shape (Nr,) for single image,
                   or a tensor of shape (B, N_max) for batch
            targets: Either a scalar tensor for single image,
                    or a tensor of shape (B,) for batch

        Returns:
            Loss value
        """
        # Ensure logits and targets have correct shapes
        if logits.dim() == 1:  # single image
            if targets.dim() != 0:
                raise RuntimeError(f"For single image, targets should be scalar, got shape {targets.shape}")
            logits = logits.unsqueeze(0)  # (1, Nr)
            targets = targets.unsqueeze(0)  # (1,)
        else:  # batch
            if logits.shape[0] != targets.shape[0]:
                raise RuntimeError(f"Batch size mismatch: logits {logits.shape[0]} vs targets {targets.shape[0]}")

        return F.cross_entropy(logits, targets, reduction=self.reduction)


class CountingHeadConfig(PretrainedConfig):
    model_type = "counting_head"

    def __init__(
        self,
        in_features: int = 1152,
        buffer_fc_dims: List[int] = [512, 256],
        count_fc_dims: List[int] = [512, 256],
        dropout: float = 0.2,
        buffer_loss_weight: float = 1.0,
        count_loss_weight: float = 1.0,
        max_buffers: int = 10,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.in_features = in_features
        self.buffer_fc_dims = buffer_fc_dims
        self.count_fc_dims = count_fc_dims
        self.dropout = dropout
        self.buffer_loss_weight = buffer_loss_weight
        self.count_loss_weight = count_loss_weight
        self.max_buffers = max_buffers


class CountingHead(PreTrainedModel):
    """CountingHead for AI City Challenge.

    This head consists of two sub-tasks:
    1. Buffer classification: predict which buffer is selected
    2. Object counting: predict number of objects in selected buffer

    Each region (buffer/object) has two feature vectors:
    - RGB features
    - Depth features
    """

    config_class = CountingHeadConfig

    def __init__(self, config: CountingHeadConfig):
        """Initialize CountingHead.

        Args:
            in_features: Dimension of input features
            buffer_fc_dims: List of dimensions for buffer classification FC layers
            count_fc_dims: List of dimensions for object counting FC layers
            dropout: Dropout rate
            buffer_loss_weight: Weight for buffer classification loss
            count_loss_weight: Weight for object counting loss
        """
        super().__init__(config)

        # Store parameters
        self.in_features = config.in_features
        self.buffer_loss_weight = config.buffer_loss_weight
        self.count_loss_weight = config.count_loss_weight
        self.max_buffers = config.max_buffers

        # Build buffer classification head
        buffer_layers = []
        prev_dim = config.in_features
        for dim in config.buffer_fc_dims:
            buffer_layers.extend([nn.Linear(prev_dim, dim), nn.ReLU(), nn.Dropout(config.dropout)])
            prev_dim = dim
        buffer_layers.append(nn.Linear(prev_dim, self.max_buffers))  # Output: logits for each buffer
        self.buffer_head = nn.Sequential(*buffer_layers)

        # Build object counting head
        count_layers = []
        prev_dim = config.in_features
        for dim in config.count_fc_dims:
            count_layers.extend([nn.Linear(prev_dim, dim), nn.ReLU(), nn.Dropout(config.dropout)])
            prev_dim = dim
        count_layers.append(nn.Linear(prev_dim, 1))  # Output: predicted count
        self.count_head = nn.Sequential(*count_layers)

        # Loss functions
        self.buffer_loss_fn = nn.CrossEntropyLoss()  # Binary cross entropy for each buffer
        self.count_loss_fn = nn.MSELoss()

    def _fuse_buffer_features(
        self, buffer_features: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse RGB and depth features for buffers.

        Args:
            buffer_features: List of B_c tuples, each tuple contains:
                - rgb_feats: (N_i, D)
                - depth_feats: (N_i, D)

        Returns:
            Tuple of:
                - fused_feats: (total_buffers, D)
                - buffer_counts: (B_c,) number of buffers per sample
                - buffer_offsets: (B_c,) starting index of each sample's buffers
        """
        # Concatenate all buffer features
        all_rgb = []
        all_depth = []
        buffer_counts = []  # Number of buffers per sample
        buffer_offsets = [0]  # Starting index of each sample's buffers

        for rgb_feats, depth_feats in buffer_features:
            n_buffers = len(rgb_feats)
            all_rgb.append(rgb_feats)
            all_depth.append(depth_feats)
            buffer_counts.append(n_buffers)
            buffer_offsets.append(buffer_offsets[-1] + n_buffers)

        # Stack all features
        all_rgb = torch.cat(all_rgb, dim=0)  # (total_buffers, D)
        all_depth = torch.cat(all_depth, dim=0)  # (total_buffers, D)
        buffer_counts = torch.tensor(buffer_counts)  # (B_c,)
        buffer_offsets = torch.tensor(buffer_offsets[:-1])  # (B_c,)

        # Fuse features
        fused_feats = 0.5 * all_rgb + 0.5 * all_depth  # (total_buffers, D)

        return fused_feats, buffer_counts, buffer_offsets

    def _fuse_object_features(
        self,
        buffer_features: List[Tuple[torch.Tensor, torch.Tensor]],
        buffer_labels: torch.Tensor,
        object_features: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    ) -> torch.Tensor:
        """Fuse features for selected buffer and its objects.

        Args:
            buffer_features: List of B_c tuples, each tuple contains:
                - rgb_feats: (N_i, D)
                - depth_feats: (N_i, D)
            buffer_labels: LongTensor of shape (B_c,) indicating which buffer is selected
            object_features: List of B_c dicts, each dict:
                - key: buffer index
                - value: tuple of (rgb_feats, depth_feats), each (M_i, D)

        Returns:
            fused_feats: (B_c, D) fused features for each sample
        """
        fused_list = []
        for i, (rgb_feats, depth_feats) in enumerate(buffer_features):
            # Get selected buffer index
            selected_idx = buffer_labels[i].item()  # Convert tensor to int

            # Get features of selected buffer
            selected_buffer_rgb = rgb_feats[selected_idx]  # (D,)
            selected_buffer_depth = depth_feats[selected_idx]  # (D,)

            # Get features of objects in selected buffer
            obj_rgb, obj_depth = object_features[i][selected_idx]  # (M_k, D)

            # Fuse buffer features
            buffer_fused = 0.5 * selected_buffer_rgb + 0.5 * selected_buffer_depth  # (D,)

            # Fuse object features by averaging
            obj_rgb_mean = obj_rgb.mean(dim=0)  # (D,)
            obj_depth_mean = obj_depth.mean(dim=0)  # (D,)
            obj_fused = 0.5 * obj_rgb_mean + 0.5 * obj_depth_mean  # (D,)

            # Final fusion: combine buffer and object features
            fused = 0.5 * buffer_fused + 0.5 * obj_fused  # (D,)
            fused_list.append(fused)

        return torch.stack(fused_list)  # (B_c, D)
    
    def _pad_buffer_features(self, buffer_features: List[Tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """Pad buffer features to fixed size.
        
        Args:
            buffer_features: List of B_c tuples, each tuple contains:
                - rgb_feats: (N_i, D)
                - depth_feats: (N_i, D)
                
        Returns:
            padded_feats: (B_c, max_buffers, D) padded features
        """
        batch_size = len(buffer_features)
        padded_feats = torch.zeros(batch_size, self.max_buffers, self.in_features, 
                                 device=buffer_features[0][0].device,
                                 dtype=buffer_features[0][0].dtype)
        
        for i, (rgb_feats, depth_feats) in enumerate(buffer_features):
            n_buffers = len(rgb_feats)
            # Fuse features
            fused = 0.5 * rgb_feats + 0.5 * depth_feats  # (N_i, D)
            
            # Pad or truncate to max_buffers
            if n_buffers <= self.max_buffers:
                padded_feats[i, :n_buffers] = fused
            else:
                padded_feats[i] = fused[:self.max_buffers]
                
        return padded_feats

    def forward(self,
                buffer_features: List[Tuple[torch.Tensor, torch.Tensor]],
                buffer_labels: Optional[torch.Tensor] = None,
                object_features: Optional[List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]] = None,
                count_labels: Optional[torch.Tensor] = None,
                is_training: bool = True) -> Dict[str, Any]:
        """Forward pass với fixed shapes.
        
        Args:
            buffer_features: List of B_c tuples, each tuple contains:
                - rgb_feats: (N_i, D)
                - depth_feats: (N_i, D)
            buffer_labels: LongTensor of shape (B_c,) indicating which buffer is selected
            object_features: List of B_c dicts, each dict:
                - key: buffer index
                - value: tuple of (rgb_feats, depth_feats), each (M_i, D)
            count_labels: Tensor of shape (B_c,) indicating number of objects
            is_training: Whether in training mode
            
        Returns:
            Dict containing:
                - logits: Dict of logits for each task (fixed shapes)
                - loss: Total loss if in training/validation mode
        """
        batch_size = len(buffer_features)
        
        # Pad buffer features to fixed size
        padded_feats = self._pad_buffer_features(buffer_features)  # (B_c, max_buffers, D)
        
        # Reshape for processing
        batch_size, max_buffers, feat_dim = padded_feats.shape
        flattened_feats = padded_feats.view(-1, feat_dim)  # (B_c * max_buffers, D)
        
        # Get buffer logits for all buffers (fixed shape)
        buffer_logits = self.buffer_head(flattened_feats)  # (B_c * max_buffers, max_buffers)
        buffer_logits = buffer_logits.view(batch_size, max_buffers, max_buffers)  # (B_c, max_buffers, max_buffers)
        
        # Get count logits (always same shape)
        if is_training and buffer_labels is not None and object_features is not None:
            # Use selected buffer features
            selected_feats = []
            for i, label in enumerate(buffer_labels):
                if label < len(buffer_features[i][0]):
                    rgb_feat = buffer_features[i][0][label]  # (D,)
                    depth_feat = buffer_features[i][1][label]  # (D,)
                    fused = 0.5 * rgb_feat + 0.5 * depth_feat
                    selected_feats.append(fused)
                else:
                    # Fallback to mean features
                    rgb_feats, depth_feats = buffer_features[i]
                    fused = 0.5 * rgb_feats.mean(dim=0) + 0.5 * depth_feats.mean(dim=0)
                    selected_feats.append(fused)
            
            selected_feats = torch.stack(selected_feats)  # (B_c, D)
            count_logits = self.count_head(selected_feats)  # (B_c, 1)
        else:
            # Use mean features (always same shape)
            mean_feats = padded_feats.mean(dim=1)  # (B_c, D)
            count_logits = self.count_head(mean_feats)  # (B_c, 1)
        
        # Prepare outputs (fixed shapes)
        outputs = {
            'logits': {
                'buffer': buffer_logits,  # (B_c, max_buffers, max_buffers)
                'count': count_logits  # (B_c, 1) - always same shape
            }
        }
        
        # Compute loss if in training/validation mode
        if is_training and buffer_labels is not None and count_labels is not None:
            # Buffer classification loss
            # Create targets for each sample
            buffer_targets = torch.zeros(batch_size, max_buffers, device=buffer_logits.device, dtype=torch.long)
            for i, label in enumerate(buffer_labels):
                if label < max_buffers:
                    buffer_targets[i, label] = 1
            
            # Use cross entropy loss
            buffer_loss = self.buffer_loss_fn(
                buffer_logits.view(-1, max_buffers),  # (B_c * max_buffers, max_buffers)
                buffer_targets.view(-1)  # (B_c * max_buffers,)
            )
            
            # Object counting loss
            count_loss = self.count_loss_fn(count_logits.squeeze(-1), count_labels.to(device=count_logits.device, dtype=count_logits.dtype))
            
            # Total loss
            total_loss = (self.buffer_loss_weight * buffer_loss + 
                         self.count_loss_weight * count_loss)
            outputs['loss'] = total_loss
            
            outputs["loss_components"] = {
                "buffer": buffer_loss,
                "count": count_loss
            }
            
        return outputs 


class RegionHeadsConfig(PretrainedConfig):
    """
    This is the main config for the RegionHeads container. It will hold the
    configurations for all the individual heads it contains.
    """

    model_type = "region_heads"

    def __init__(
        self,
        distance: dict = None,
        left_right: dict = None,
        multiple_choice: dict = None,
        counting: dict = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.distance = distance or {}
        self.left_right = left_right or {}
        self.multiple_choice = multiple_choice or {}
        self.counting = counting or {}


class RegionHeads(PreTrainedModel):
    config_class = RegionHeadsConfig

    def __init__(self, config: RegionHeadsConfig):
        super().__init__(config)
        self.config = config
        self.heads = nn.ModuleDict()
        
        
        # Khởi tạo các heads
        if config.distance["enabled"]:
            self.heads["distance"] = DistanceHead(DistanceHeadConfig(**config.distance["distance_cfg"]))
            
        if config.left_right["enabled"]:
            self.heads["left_right"] = LeftRightHead(LeftRightHeadConfig(**config.left_right["left_right_cfg"]))
        
        if config.multiple_choice["enabled"]:
            self.heads["multiple_choice"] = MultipleChoiceHead(MultipleChoiceHeadConfig(**config.multiple_choice["multiple_choice_cfg"]))
        
        if config.counting["enabled"]:
            self.heads["counting"] = CountingHead(CountingHeadConfig(**config.counting["counting_cfg"]))
        

    def _create_dummy_input(self, head_name: str, feature_dim: int, device, dtype):
        """
        Creates a minimal, valid dummy input batch for a given head with the correct dimensions.
        For multiple GPU training purposes, ensure all heads run on all GPUs.
        dummy_input will be used if have no real data for a head in the batch.
        """
        B = 1 # Batch size of 1 for the dummy input

        if head_name == "distance":
            dummy_rgb = torch.zeros((2, feature_dim), device=device, dtype=dtype)
            dummy_depth = torch.zeros((2, feature_dim), device=device, dtype=dtype)
            dummy_input = [(dummy_rgb, dummy_depth)]
            dummy_labels = torch.zeros(B, dtype=dtype, device=device)
            return dummy_input, dummy_labels
        
        elif head_name == "left_right":
            dummy_rgb = torch.zeros((2, feature_dim), device=device, dtype=dtype)
            dummy_depth = torch.zeros((2, feature_dim), device=device, dtype=dtype)
            dummy_input = [(dummy_rgb, dummy_depth)]
            dummy_labels = torch.zeros(B, dtype=torch.long, device=device)
            return dummy_input, dummy_labels

        elif head_name == "multiple_choice":
            dummy_rgb = torch.zeros((1, feature_dim), device=device, dtype=dtype)
            dummy_depth = torch.zeros((1, feature_dim), device=device, dtype=dtype)
            dummy_input = [(dummy_rgb, dummy_depth)]
            dummy_labels = torch.zeros(B, dtype=torch.long, device=device)
            return dummy_input, dummy_labels

        elif head_name == "counting":
            dummy_buffer_rgb = torch.zeros((1, feature_dim), device=device, dtype=dtype)
            dummy_buffer_depth = torch.zeros((1, feature_dim), device=device, dtype=dtype)
            dummy_buffer_features = [(dummy_buffer_rgb, dummy_buffer_depth)]
            dummy_buffer_labels = torch.zeros(B, dtype=torch.long, device=device)
            
            dummy_object_rgb = torch.zeros((1, feature_dim), device=device, dtype=dtype)
            dummy_object_depth = torch.zeros((1, feature_dim), device=device, dtype=dtype)
            dummy_object_features = [{0: (dummy_object_rgb, dummy_object_depth)}]
            
            dummy_count_labels = torch.zeros(B, dtype=dtype, device=device)
            return (dummy_buffer_features, dummy_buffer_labels, dummy_object_features, dummy_count_labels), None

        return None, None

    def forward(self, rgb_embeds, depth_embeds, aux_task_infos):
        """
        Args:
            rgb_embeds: List of Tensor, each shape [Nr, F], Nr different for each
            depth_embeds: List of Tensor, each shape [Nr, F], Nr different for each
            aux_task_infos: List of Dict that contain info for each sample to compute loss
        """
        
        outputs = {}
        total_dummy_loss = torch.tensor(0.0, device=rgb_embeds[0].device, dtype=rgb_embeds[0].dtype)
        task_batches = {name: {"rgbs": [], "depths": [], "labels": [], "infos": []} for name in self.heads.keys()}
        ref_device = rgb_embeds[0].device
        ref_dtype = rgb_embeds[0].dtype
        feature_dim = rgb_embeds[0].shape[1]

        # get batch of each category
        for i, info in enumerate(aux_task_infos):
            task_type = info.get("task_type")
            if task_type in self.heads and rgb_embeds[i] is not None:
                task_batches[task_type]["rgbs"].append(rgb_embeds[i])
                task_batches[task_type]["depths"].append(depth_embeds[i])
                task_batches[task_type]["labels"].append(info.get("target"))
                task_batches[task_type]["infos"].append(info)
        
        # Distance Head
        if "distance" in self.heads:
            if task_batches["distance"]["rgbs"]:
                batch = task_batches["distance"]
                _input = [
                    (
                        rgb[info["region_targets"]],
                        depth[info["region_targets"]],
                    )  # List[Tuple(Tensor[Nr, F], Tensor[Nr, F])]
                    for rgb, depth, info in zip(
                        batch["rgbs"], batch["depths"], batch["infos"]
                    )  # infos[i]['region_targets'], ex: [1, 3]
                ]  # List[Tuple[Tensor, Tensor]]
                # Get labels
                targets = torch.tensor(
                    [label[0] for label in batch["labels"]], device=batch["rgbs"][0].device, dtype=batch["rgbs"][0].dtype
                )  # [B_small,]
                # pass through head
                _outputs = self.heads["distance"](_input, targets)  # Dict[logits, loss]
                outputs["distance"] = _outputs  # include predictions and loss
                
            else: # No real data, run a dummy pass
                dummy_input, dummy_labels = self._create_dummy_input("distance", feature_dim, ref_device, ref_dtype)
                dummy_output = self.heads["distance"](dummy_input, dummy_labels)
                total_dummy_loss += dummy_output['loss'] * 0.0

        # # Left_Right
        # if "left_right" in self.heads:
        #     if task_batches["left_right"]["rgbs"]:
        #         batch = task_batches["left_right"]

        #         # always have 2 region in the Left/Right question
        #         _input = [
        #             (rgb[:2], depth[:2]) for rgb, depth in zip(batch["rgbs"], batch["depths"])
        #         ]  # List[Tuple[Tensor, Tensor]], each [2, F]
        #         labels = torch.tensor(
        #             [label[0] for label in batch["labels"]],
        #             dtype=torch.long,
        #             device=batch["rgbs"][0].device,
        #         )  # [B,]
        #         _outputs = self.heads["left_right"](_input, labels)  # Dict
        #         outputs["left_right"] = _outputs
        #     else: # No real data, run a dummy pass
        #         dummy_input, dummy_labels = self._create_dummy_input("left_right", feature_dim, ref_device, ref_dtype)
        #         dummy_output = self.heads["left_right"](dummy_input, dummy_labels)
        #         total_dummy_loss += dummy_output['loss'] * 0.0

        # # Multiple Choice
        # if "multiple_choice" in self.heads:
        #     if task_batches["multiple_choice"]["rgbs"]:
        #         batch = task_batches["multiple_choice"]
        #         _input = [(rgb, depth) for rgb, depth in zip(batch["rgbs"], batch["depths"])]
        #         labels = torch.tensor(
        #             [label[0] for label in batch["labels"]],
        #             dtype=torch.long,
        #             device=batch["rgbs"][0].device,
        #         )
        #         _outputs = self.heads["multiple_choice"](_input, labels)
        #         outputs["multiple_choice"] = _outputs
        #     else: # No real data, run a dummy pass
        #         dummy_input, dummy_labels = self._create_dummy_input("multiple_choice", feature_dim, ref_device, ref_dtype)
        #         dummy_output = self.heads["multiple_choice"](dummy_input, dummy_labels)
        #         total_dummy_loss += dummy_output['loss'] * 0.0

        # # Counting
        # if "counting" in self.heads:
        #     if task_batches["counting"]["rgbs"]:
        #         batch = task_batches["counting"]
        #         # for buffer_head
        #         buffer_features = [
        #             (rgb[info["buffers"]], depth[info["buffers"]])
        #             for rgb, depth, info in zip(batch["rgbs"], batch["depths"], batch["infos"])
        #         ]  # List[Tuple[rgb, depth]]
        #         buffer_labels = torch.tensor(
        #             [info["buffer_answer"][0] for info in batch["infos"]], dtype=torch.long, device=batch["rgbs"][0].device
        #         )  # index of buffer choosed
        #         # for count_head
        #         object_features = [
        #             {info["buffer_answer"].item(): [rgb[info["pallets_in_answer"]], depth[info["pallets_in_answer"]]]}
        #             for info, rgb, depth in zip(batch["infos"], batch["rgbs"], batch["depths"])
        #         ]  # List[Dict[buffer_index:[Tuple[rgb, depth]]]]
        #         count_labels = torch.tensor(
        #             [label[0] for label in batch["labels"]], device=batch["rgbs"][0].device, dtype=batch["rgbs"][0].dtype
        #         )  # [B,]

        #         _outputs = self.heads["counting"](buffer_features, buffer_labels, object_features, count_labels)
        #         outputs["counting"] = _outputs
        #     else: # No real data, run a dummy pass
        #         dummy_input, _ = self._create_dummy_input("counting", feature_dim, ref_device, ref_dtype)
        #         dummy_output = self.heads["counting"](*dummy_input)
        #         total_dummy_loss += dummy_output['loss'] * 0.0

        if isinstance(total_dummy_loss, float):
             # Ensure it's a tensor on the correct device for the final addition
             if len(rgb_embeds) > 0:
                 total_dummy_loss = torch.tensor(total_dummy_loss, device=rgb_embeds[0].device, dtype=rgb_embeds[0].dtype)
             else: # Handle case where batch is completely empty
                 total_dummy_loss = torch.tensor(0.0, device=rgb_embeds[0].device, dtype=rgb_embeds[0].dtype)


        return outputs, total_dummy_loss
