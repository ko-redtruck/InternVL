import logging
import math
import os
import random
import sys
import traceback
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import Dict, Literal, Optional

import numpy as np

try:
    import orjson as json
except:
    import json

import torch
import torch.distributed as dist
import transformers
from internvl.dist_utils import init_dist
from internvl.model.internlm2.modeling_internlm2 import InternLM2ForCausalLM
from internvl.model.internvl_chat import (InternVisionConfig,
                                          InternVisionModel,
                                          InternVLChatConfig,
                                          InternVLChatModel)
from internvl.patch import (concat_pad_data_collator,
                            replace_internlm2_attention_class,
                            replace_llama_attention_class,
                            replace_llama_rmsnorm_with_fused_rmsnorm,
                            replace_phi3_attention_class,
                            replace_qwen2_attention_class,
                            replace_train_dataloader, replace_train_sampler)
from internvl.train.constants import (BOX_END_TOKEN, BOX_START_TOKEN,
                                      IMG_CONTEXT_TOKEN, IMG_END_TOKEN,
                                      IMG_START_TOKEN, QUAD_END_TOKEN,
                                      QUAD_START_TOKEN, REF_END_TOKEN,
                                      REF_START_TOKEN)
from internvl.train.dataset import (ConcatDataset, TCSLoader,
                                    WeightedConcatDataset, build_transform,
                                    check_conversations_repetition,
                                    dynamic_preprocess, preprocess,
                                    preprocess_internlm,
                                    preprocess_internvl2_5, preprocess_mpt,
                                    preprocess_phi3)
from internvl.train.dataset_packed import PackedDataset, packed_collate_fn
from PIL import Image, ImageFile, PngImagePlugin, UnidentifiedImageError
from torch.utils.data import Dataset
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          HfArgumentParser, Trainer, TrainingArguments,
                          set_seed)
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils.logging import (enable_default_handler,
                                        enable_explicit_format, set_verbosity)
from .quantize import quantize_embeddings, dequantize_embeddings, evaluate_quantization_l1

model = "OpenGVLab/InternVL3-1B"

config = InternVLChatConfig.from_pretrained(model)
config.num_labels = 9

model = InternVLChatModel.from_pretrained(model, torch_dtype=torch.bfloat16, config=config, use_flash_attn=False)

print(model)

import torch
from PIL import Image
from internvl.train.dataset import build_transform, dynamic_preprocess
from transformers import AutoTokenizer
from internvl.model.internvl_chat.modeling_internvl_classifier import InternVLClassifierModel
from internvl.train.constants import IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("OpenGVLab/InternVL3-1B", use_fast=True)

# Image
image = Image.open("/tmp/elsa_prompt_images/GSV_109-2_focused.png").convert("RGB")

# Preprocess
image_size = model.config.force_image_size or model.config.vision_config.image_size
transform = build_transform(is_train=False, input_size=image_size, pad2square=False, normalize_type="imagenet")

# Dynamic tiling
tiles = dynamic_preprocess(image)
pixel_values = torch.stack([transform(t) for t in tiles])  # [num_patches, 3, S, S]

# Device/dtype
vision_weight = model.vision_model.embeddings.patch_embedding.weight
pixel_values = pixel_values.to(device=vision_weight.device, dtype=vision_weight.dtype)

# Build classifier, reuse pretrained vision backbone
classifier = InternVLClassifierModel(config=config, vision_model=model.vision_model)
classifier.set_image_context_token_id(tokenizer, IMG_CONTEXT_TOKEN)
classifier = classifier.to(device=vision_weight.device, dtype=vision_weight.dtype)
classifier.eval()

# Build prompt with the correct number of IMG_CONTEXT tokens
num_patches = pixel_values.shape[0]
image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * (classifier.num_image_token * num_patches) + IMG_END_TOKEN
prompt = image_tokens  # no extra text needed for classification

enc = tokenizer(prompt, return_tensors='pt')
input_ids = enc['input_ids'].to(vision_weight.device)
attention_mask = enc['attention_mask'].to(vision_weight.device)

# Forward
with torch.no_grad():
    vit_features = model.extract_feature(pixel_values)

    # Quantize and evaluate using vit_features
    vf_np = vit_features.detach().float().cpu().numpy()
    # Compute ranges over the last (feature) dimension across all other axes
    vf_flat = vf_np.reshape(-1, vf_np.shape[-1])
    ranges = np.vstack((np.min(vf_flat, axis=0), np.max(vf_flat, axis=0)))
    # Ensure non-zero range for constant dimensions to avoid division by zero in library quantizer
    same_mask = ranges[1, :] == ranges[0, :]
    if np.any(same_mask):
        ranges[1, same_mask] = ranges[0, same_mask] + 1e-6
    q_vit = quantize_embeddings(vf_np, precision="uint8", ranges=ranges)
    l1_mean = evaluate_quantization_l1(vf_np, q_vit, precision="uint8", ranges=ranges, reduction="mean")
    print(f"vit_features quantization L1 (mean): {l1_mean:.6f}")

    out = classifier(
        pixel_values=pixel_values,
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_dict=True,
        pooling="last",
    )

print(out["logits"])  # shape [1, num_labels]
