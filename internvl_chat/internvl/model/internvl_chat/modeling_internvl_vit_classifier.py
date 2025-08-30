# --------------------------------------------------------
# InternVL
# Copyright (c) 2024 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

from typing import List, Optional, Tuple, Union

import torch
from torch import nn
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging

from .configuration_internvl_chat import InternVLChatConfig
from .modeling_intern_vit import InternVisionModel, has_flash_attn

logger = logging.get_logger(__name__)


class InternVLVitOnlyClassifier(PreTrainedModel):
    """
    ViT-only baseline classifier.
    - Extracts CLS features from the InternVisionModel (optionally mean over patch tokens)
    - Aggregates across dynamic tiles per sample (mean)
    - Applies an MLP head for multi-label classification (BCEWithLogitsLoss)

    Inputs:
    - pixel_values: FloatTensor [num_tiles_total, 3, S, S]
    - num_tiles_per_sample: LongTensor [B] with counts summing to num_tiles_total
    - labels: FloatTensor [B, num_labels] with multi-label targets in {0,1}
    """

    config_class = InternVLChatConfig
    main_input_name = "pixel_values"
    base_model_prefix = "vit_classifier"

    def __init__(self, config: InternVLChatConfig, vision_model: Optional[InternVisionModel] = None,
                 use_flash_attn: bool = False, pool: str = "cls"):
        super().__init__(config)
        self.pool = pool  # "cls" or "mean"

        # Vision
        use_flash_attn = use_flash_attn if has_flash_attn else False
        config.vision_config.use_flash_attn = True if use_flash_attn else False
        self.vision_model = vision_model if vision_model is not None else InternVisionModel(config.vision_config)

        hidden_size = config.vision_config.hidden_size

        # Simple MLP head
        self.num_labels = getattr(config, "num_labels", 9)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, self.num_labels),
        )
        self.criterion = nn.BCEWithLogitsLoss()

    def _tile_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # Ensure inputs match the vision model compute dtype/device
        vision_weight = self.vision_model.embeddings.patch_embedding.weight
        pixel_values = pixel_values.to(device=vision_weight.device, dtype=vision_weight.dtype)
        # Forward through ViT encoder
        outputs = self.vision_model(pixel_values=pixel_values, output_hidden_states=False, return_dict=True)
        last_hidden = outputs.last_hidden_state  # [B_tiles, 1 + P, H]
        if self.pool == "cls":
            feats = last_hidden[:, 0, :]  # CLS
        else:
            feats = last_hidden[:, 1:, :].mean(dim=1)
        return feats  # [B_tiles, H]

    def forward(
        self,
        pixel_values: torch.FloatTensor,
        num_tiles_per_sample: Optional[torch.LongTensor] = None,
        labels: Optional[torch.FloatTensor] = None,
        return_dict: bool = True,
    ) -> Union[Tuple, dict]:
        # Compute tile-level features
        tile_feats = self._tile_features(pixel_values)  # [T_tot, H]

        # Aggregate tiles per sample
        if num_tiles_per_sample is None:
            # assume one tile per sample
            sample_feats = tile_feats
        else:
            assert num_tiles_per_sample.sum().item() == tile_feats.size(0)
            sample_feats = []
            start = 0
            for count in num_tiles_per_sample.tolist():
                end = start + int(count)
                sample_feats.append(tile_feats[start:end].mean(dim=0))
                start = end
            sample_feats = torch.stack(sample_feats, dim=0)  # [B, H]

        logits = self.head(sample_feats)  # [B, C]
        loss = None
        if labels is not None:
            loss = self.criterion(logits, labels.to(logits.dtype))

        if not return_dict:
            return (logits,) if loss is None else (loss, logits)

        return {
            "loss": loss,
            "logits": logits,
            "features": sample_feats,
        } 