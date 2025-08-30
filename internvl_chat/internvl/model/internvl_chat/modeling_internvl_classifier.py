# --------------------------------------------------------
# InternVL
# Copyright (c) 2024 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging

from .configuration_internvl_chat import InternVLChatConfig
from .modeling_intern_vit import InternVisionModel, has_flash_attn

logger = logging.get_logger(__name__)


class InternVLClassifierModel(PreTrainedModel):
    """
    A lightweight classifier that reuses the InternVL vision encoder and replaces the LLM with a tiny
    Transformer encoder for sequence-level classification.

    It consumes tokenized sequences where image placeholder tokens are present, replaces repeated
    IMG_CONTEXT_TOKEN embeddings with visual features, then applies a TransformerEncoder and a
    linear head to predict one of `num_labels` classes. No decoding/generation.

    Expected inputs:
    - pixel_values: FloatTensor of shape [num_image_tiles, 3, S, S]
    - input_ids: LongTensor of shape [B, N]
    - attention_mask: LongTensor or BoolTensor of shape [B, N] (1 for valid tokens, 0 for padding)

    The number of IMG_CONTEXT_TOKEN occurrences across the batch must equal
    num_image_tiles * num_image_token.
    """

    config_class = InternVLChatConfig
    main_input_name = "pixel_values"
    base_model_prefix = "classifier"

    def __init__(self, config: InternVLChatConfig, vision_model: Optional[InternVisionModel] = None,
                 use_flash_attn: bool = True):
        super().__init__(config)

        # Vision settings
        image_size = config.force_image_size or config.vision_config.image_size
        patch_size = config.vision_config.patch_size
        self.patch_size = patch_size
        self.downsample_ratio = config.downsample_ratio
        self.num_image_token = int((image_size // patch_size) ** 2 * (config.downsample_ratio ** 2))

        # Enable Flash Attention if supported (vision only)
        use_flash_attn = use_flash_attn if has_flash_attn else False
        config.vision_config.use_flash_attn = True if use_flash_attn else False

        logger.info(f"[Classifier] num_image_token: {self.num_image_token}")

        # Modules
        self.vision_model = vision_model if vision_model is not None else InternVisionModel(config.vision_config)

        vit_hidden_size = config.vision_config.hidden_size
        hidden_size = config.llm_config.hidden_size  # reuse as the unified text/vision hidden size

        # Project ViT tokens to the classifier hidden size (same as LLM hidden size)
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size * int(1 / self.downsample_ratio) ** 2),
            nn.Linear(vit_hidden_size * int(1 / self.downsample_ratio) ** 2, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

        # Token embedding for text (small, trainable). Reuse vocab size from llm_config
        self.token_embeddings = nn.Embedding(config.llm_config.vocab_size, hidden_size)

        # Positional embeddings (learned absolute). Generation not required, so no RoPE/KV cache
        self.max_position_embeddings = getattr(config.llm_config, "max_position_embeddings", 4096)
        self.position_embeddings = nn.Embedding(self.max_position_embeddings, hidden_size)

        # Lightweight Transformer encoder
        num_layers = getattr(config.llm_config, "num_hidden_layers", 4)
        num_heads = getattr(config.llm_config, "num_attention_heads", 8)
        dropout = getattr(config.llm_config, "dropout", 0.0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=getattr(config.llm_config, "intermediate_size", hidden_size * 4),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classifier head
        self.num_labels = getattr(config, "num_labels", 9)
        self.classifier = nn.Linear(hidden_size, self.num_labels)

        # Runtime fields
        self.img_context_token_id: Optional[int] = None

    # --- Utilities ---

    def set_image_context_token_id(self, tokenizer, img_context_token: str = "<IMG_CONTEXT>") -> int:
        token_id = tokenizer.convert_tokens_to_ids(img_context_token)
        self.img_context_token_id = int(token_id)
        return self.img_context_token_id

    # --- Vision feature extraction (copied from chat model) ---

    def pixel_shuffle(self, x: torch.Tensor, scale_factor: float = 0.5) -> torch.Tensor:
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(n, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor * scale_factor)))
        x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values: torch.FloatTensor) -> torch.Tensor:
        # Select hidden states
        select_layer = self.config.select_layer
        if select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True,
            ).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True,
            ).hidden_states[select_layer]
        vit_embeds = vit_embeds[:, 1:, :]  # drop CLS

        height_width = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], height_width, height_width, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)
        return vit_embeds  # [num_tiles, num_image_token, hidden]

    # --- Core forward ---

    def forward(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        img_context_token_id: Optional[int] = None,
        pooling: str = "last",  # one of {"mean", "last"}
        causal: bool = False,
        return_dict: bool = True,
    ) -> Union[Tuple, Dict]:
        """
        Replaces IMG_CONTEXT_TOKEN embeddings with visual features and runs a small Transformer encoder
        to produce classification logits.
        """
        device = input_ids.device
        batch_size, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)

        if img_context_token_id is not None:
            self.img_context_token_id = int(img_context_token_id)
        assert self.img_context_token_id is not None, "img_context_token_id must be set from the tokenizer."

        # 1) Build initial token embeddings
        input_embeds = self.token_embeddings(input_ids)  # [B, N, H]

        # 2) Compute visual features and replace at IMG_CONTEXT_TOKEN positions
        vit_embeds = self.extract_feature(pixel_values)  # [num_tiles, T, H]
        hidden_size = input_embeds.shape[-1]

        # Flatten sequence for easy boolean assignment
        input_embeds_flat = input_embeds.reshape(batch_size * seq_len, hidden_size)
        input_ids_flat = input_ids.reshape(batch_size * seq_len)
        selected = (input_ids_flat == self.img_context_token_id)

        # Ensure counts line up
        expected_visual_slots = int(selected.sum().item())
        available_visual_tokens = int(vit_embeds.numel() // hidden_size)
        if available_visual_tokens < expected_visual_slots:
            # Truncate selection to available tokens to avoid shape mismatch
            selected_indices = torch.nonzero(selected, as_tuple=False).squeeze(-1)
            selected_indices = selected_indices[:available_visual_tokens]
            selected = torch.zeros_like(selected)
            selected[selected_indices] = True
            logger.warning(
                f"[Classifier] Truncated visual tokens: expected {expected_visual_slots}, "
                f"available {available_visual_tokens}."
            )

        input_embeds_flat[selected] = vit_embeds.reshape(-1, hidden_size)[: int(selected.sum().item())]
        input_embeds = input_embeds_flat.view(batch_size, seq_len, hidden_size)

        # 3) Add positional embeddings
        # Positions: 0..seq_len-1 regardless of padding; encoder will mask pads
        position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        position_ids = torch.clamp(position_ids, max=self.max_position_embeddings - 1)
        position_embeds = self.position_embeddings(position_ids)
        input_embeds = input_embeds + position_embeds

        # 4) Encoder mask
        # TransformerEncoder expects src_key_padding_mask with True at padding positions
        src_key_padding_mask = ~(attention_mask.bool())

        # Optional causal mask (upper triangular) for self-attention
        if causal:
            causal_mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
            causal_mask = torch.triu(causal_mask, diagonal=1)
        else:
            causal_mask = None

        # 5) Encode
        encoded = self.encoder(
            input_embeds,  # [B, N, H]
            mask=causal_mask,
            src_key_padding_mask=src_key_padding_mask,
        )  # [B, N, H]

        # 6) Pool and classify
        if pooling == "last":
            last_indices = attention_mask.long().sum(dim=-1) - 1  # [B]
            pooled = encoded[torch.arange(batch_size, device=device), last_indices]
        else:  # mean pooling over valid tokens
            lengths = attention_mask.sum(dim=-1, keepdim=True).clamp(min=1)
            pooled = (encoded * attention_mask.unsqueeze(-1)).sum(dim=1) / lengths

        logits = self.classifier(pooled)  # [B, num_labels]

        loss = None
        if labels is not None:
            # Multi-label vs single-label detection
            if labels.dtype in (torch.float16, torch.float32, torch.bfloat16) or labels.ndim == 2:
                # Expect shape [B, num_labels], float targets in {0,1}
                loss_fct = nn.BCEWithLogitsLoss()
                loss = loss_fct(logits, labels.to(logits.dtype))
            else:
                # Single-label classification (optional)
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            return (logits,) if loss is None else (loss, logits)

        return {
            "loss": loss,
            "logits": logits,
        } 