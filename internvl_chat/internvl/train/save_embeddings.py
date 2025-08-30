import argparse
import json
import os
from typing import Dict, List, Tuple

import torch
from PIL import Image
from safetensors.torch import save_file

from internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel
from internvl.train.dataset import build_transform, dynamic_preprocess
from tqdm import tqdm

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="OpenGVLab/InternVL3-1B")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    return parser.parse_args()


def load_jsonl(path: str) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sample_id = str(obj["image"])  # must exist in jsonl
            image_path = obj["image"]   # must exist in jsonl
            items.append((sample_id, image_path))
    return items


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = InternVLChatConfig.from_pretrained(args.model_name)
    model = InternVLChatModel.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        config=config,
        use_flash_attn=False,
    )
    if device.type == "cuda":
        model.cuda()
    model.eval()

    image_size = config.force_image_size or config.vision_config.image_size
    transform = build_transform(is_train=False, input_size=image_size, pad2square=False, normalize_type="imagenet")

    items = load_jsonl(args.input_jsonl)

    embeddings: Dict[str, torch.Tensor] = {}

    # Determine target dtype/device for pixels from vision embedding
    vision_weight = model.vision_model.embeddings.patch_embedding.weight
    target_device = vision_weight.device
    target_dtype = vision_weight.dtype

    batch_pixel_values: List[torch.Tensor] = []
    batch_sample_ids: List[str] = []
    batch_num_tiles: List[int] = []

    def flush_batch() -> None:
        nonlocal batch_pixel_values, batch_sample_ids, batch_num_tiles
        if not batch_pixel_values:
            return
        with torch.no_grad():
            pixels = torch.cat(batch_pixel_values, dim=0).to(device=target_device, dtype=target_dtype)
            feats = model.extract_feature(pixels)  # [sum_T, D]
            # Split back per sample
            start = 0
            for sample_id, num in zip(batch_sample_ids, batch_num_tiles):
                end = start + num
                embeddings[sample_id] = feats[start:end].detach().cpu()
                start = end
        # reset batch
        batch_pixel_values = []
        batch_sample_ids = []
        batch_num_tiles = []

    with torch.no_grad():
        for sample_id, image_path in tqdm(items):
            image = Image.open(image_path).convert("RGB")
            tiles = dynamic_preprocess(image)
            pixel_values = torch.stack([transform(t) for t in tiles])  # [T, 3, S, S]
            num_tiles = pixel_values.shape[0]

            batch_pixel_values.append(pixel_values)
            batch_sample_ids.append(sample_id)
            batch_num_tiles.append(num_tiles)

            if len(batch_sample_ids) >= args.batch_size:
                flush_batch()

        # Flush remaining
        flush_batch()

    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    save_file(embeddings, args.output_path)


if __name__ == "__main__":
    main()
