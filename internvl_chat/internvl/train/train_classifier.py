import argparse
import os
import time
from dataclasses import dataclass
from typing import List, Optional

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

import wandb

from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from internvl.model.internvl_chat import InternVLChatConfig
from internvl.model.internvl_chat.modeling_internvl_classifier import InternVLClassifierModel
from internvl.model.internvl_chat.modeling_internvl_vit_classifier import InternVLVitOnlyClassifier
from internvl.train.dataset import build_transform, dynamic_preprocess
from internvl.train.constants import IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN
import random


@dataclass
class Sample:
    image_path: str
    labels: List[int]  # multi-label indices


class MultiLabelImageDataset(Dataset):
    def __init__(
        self,
        samples: List[Sample],
        num_labels: int,
        image_size: int,
        min_tiles: int = 1,
        max_tiles: int = 6,
        use_thumbnail: bool = False,
        normalize_type: str = "imagenet",
        is_train: bool = True,
    ):
        self.samples = samples
        self.num_labels = num_labels
        self.image_size = image_size
        self.min_tiles = min_tiles
        self.max_tiles = max_tiles
        self.use_thumbnail = use_thumbnail
        self.transform = build_transform(is_train=is_train, input_size=image_size, pad2square=False, normalize_type=normalize_type)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = Image.open(s.image_path).convert("RGB")
        tiles = dynamic_preprocess(image, min_num=self.min_tiles, max_num=self.max_tiles, image_size=self.image_size, use_thumbnail=self.use_thumbnail)
        pixel_values = torch.stack([self.transform(t) for t in tiles])  # [num_tiles, 3, S, S]
        labels = torch.zeros(self.num_labels, dtype=torch.float32)
        if len(s.labels) > 0:
            labels[s.labels] = 1.0
        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "num_tiles": pixel_values.shape[0],
        }


def collate_fn(batch, arch: str, tokenizer: Optional[AutoTokenizer], num_image_token: Optional[int]):
    prompts = []
    pixel_values_list = []
    labels = []
    num_tiles_per_sample = []
    for item in batch:
        num_tiles = item["num_tiles"]
        if arch == "fusion":
            assert tokenizer is not None and num_image_token is not None
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * (num_image_token * num_tiles) + IMG_END_TOKEN
            prompts.append(image_tokens)
        pixel_values_list.append(item["pixel_values"])  # [T, 3, S, S]
        labels.append(item["labels"])  # [C]
        num_tiles_per_sample.append(num_tiles)

    input_ids = attention_mask = None
    if arch == "fusion":
        enc = tokenizer(prompts, padding=True, return_tensors="pt")
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

    pixel_values = torch.cat(pixel_values_list, dim=0)
    labels = torch.stack(labels, dim=0)
    num_tiles_per_sample = torch.tensor(num_tiles_per_sample, dtype=torch.long)

    batch_out = {
        "pixel_values": pixel_values,
        "labels": labels,
        "num_tiles_per_sample": num_tiles_per_sample,
    }
    if input_ids is not None:
        batch_out["input_ids"] = input_ids
        batch_out["attention_mask"] = attention_mask
    return batch_out


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Config and model
    config = InternVLChatConfig.from_pretrained(args.model_name)
    config.num_labels = args.num_labels
    # shrink encoder if requested
    if args.hidden_size is not None:
        config.llm_config.hidden_size = args.hidden_size
    if args.intermediate_size is not None:
        config.llm_config.intermediate_size = args.intermediate_size
    if args.num_layers is not None:
        config.llm_config.num_hidden_layers = args.num_layers
    if args.num_heads is not None:
        config.llm_config.num_attention_heads = args.num_heads

    # Tokenizer and special token id (only for fusion arch)
    tokenizer = None
    if args.arch == "fusion":
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    image_size = config.force_image_size or config.vision_config.image_size

    # Data
    def load_samples(path: str) -> List[Sample]:
        import json
        samples = []
        with open(path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                samples.append(Sample(image_path=obj["image"], labels=list(map(int, obj["labels"]))))
        return samples

    train_samples = load_samples(args.train_data)
    val_samples = load_samples(args.val_data) if args.val_data else []

    # Optional split if no explicit val_data provided
    if not val_samples and args.val_split > 0.0:
        rng = random.Random(args.seed)
        indices = list(range(len(train_samples)))
        rng.shuffle(indices)
        val_count = max(1, int(len(indices) * args.val_split))
        val_idx = set(indices[:val_count])
        new_train = [train_samples[i] for i in indices[val_count:]]
        new_val = [train_samples[i] for i in indices[:val_count]]
        print(f"Using validation split from training data: val_split={args.val_split}, train={len(new_train)}, val={len(new_val)}")
        train_samples, val_samples = new_train, new_val
    elif val_samples:
        print(f"Using explicit validation file: {args.val_data} (val samples={len(val_samples)})")
    else:
        print("No validation set provided; training without validation")

    train_ds = MultiLabelImageDataset(train_samples, args.num_labels, image_size, args.min_tiles, args.max_tiles, args.use_thumbnail, is_train=True)
    val_ds = MultiLabelImageDataset(val_samples, args.num_labels, image_size, args.min_tiles, args.max_tiles, args.use_thumbnail, is_train=False) if val_samples else None

    num_image_token = int((image_size // config.vision_config.patch_size) ** 2 * (config.downsample_ratio ** 2)) if args.arch == "fusion" else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=lambda b: collate_fn(b, args.arch, tokenizer, num_image_token),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=lambda b: collate_fn(b, args.arch, tokenizer, num_image_token),
    ) if val_ds else None

    # Model selection
    if args.arch == "fusion":
        classifier = InternVLClassifierModel(config=config)
        classifier.set_image_context_token_id(tokenizer, IMG_CONTEXT_TOKEN)
    else:  # vit-only
        classifier = InternVLVitOnlyClassifier(config=config, pool=args.pool)

    # Optimizer & scheduler
    classifier.to(device)
    optim = torch.optim.AdamW(classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = int(total_steps * args.warmup_ratio)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    # wandb
    if args.wandb:
        wandb.init(project=args.wandb_project, name=args.run_name or None, config=vars(args))
        wandb.watch(classifier, log="all", log_freq=50)

    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)

    def run_epoch(loader, is_train: bool):
        classifier.train(is_train)
        epoch_loss = 0.0
        epoch_correct = 0.0
        epoch_count = 0
        for step, batch in enumerate(loader):
            labels = batch["labels"].to(device)

            pixel_values = batch["pixel_values"]
            vision_weight = classifier.vision_model.embeddings.patch_embedding.weight
            pixel_values = pixel_values.to(device=vision_weight.device, dtype=vision_weight.dtype)

            with torch.amp.autocast('cuda', enabled=args.amp):
                if args.arch == "fusion":
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    out = classifier(
                        pixel_values=pixel_values,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        return_dict=True,
                        causal=False,
                        pooling="last",
                    )
                else:
                    num_tiles_per_sample = batch["num_tiles_per_sample"].to(device)
                    out = classifier(
                        pixel_values=pixel_values,
                        num_tiles_per_sample=num_tiles_per_sample,
                        labels=labels,
                        return_dict=True,
                    )
                loss = out["loss"]

            if is_train:
                optim.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
                sched.step()

            epoch_loss += loss.detach().item() * labels.size(0)

            logits = out["logits"].detach()
            preds = (logits.sigmoid() > 0.5).float()
            epoch_correct += (preds.eq(labels)).float().mean(dim=1).sum().item()
            epoch_count += labels.size(0)

            if args.wandb and (step % args.log_every == 0):
                wandb.log({
                    ("train/loss" if is_train else "val/loss"): loss.item(),
                    ("train/lr" if is_train else "val/lr"): optim.param_groups[0]["lr"],
                })

        return epoch_loss / max(1, epoch_count), epoch_correct / max(1, epoch_count)

    best_val = float("inf")
    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss, train_acc = run_epoch(train_loader, True)
        if args.wandb:
            wandb.log({"epoch": epoch, "train/epoch_loss": train_loss, "train/epoch_acc": train_acc})
        val_loss = val_acc = None
        if val_loader is not None:
            val_loss, val_acc = run_epoch(val_loader, False)
            if args.wandb:
                wandb.log({"epoch": epoch, "val/epoch_loss": val_loss, "val/epoch_acc": val_acc})
            if val_loss < best_val:
                best_val = val_loss
                os.makedirs(args.output_dir, exist_ok=True)
                torch.save(classifier.state_dict(), os.path.join(args.output_dir, "best.pt"))
        dt = time.time() - t0
        print(f"epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss} val_acc={val_acc} time={dt:.1f}s")

    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(classifier.state_dict(), os.path.join(args.output_dir, "last.pt"))

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="OpenGVLab/InternVL3-1B")
    p.add_argument("--train_data", type=str, required=True, help="JSONL with fields: image (abs path), labels (list of ints)")
    p.add_argument("--val_data", type=str, default="", help="optional JSONL for validation")
    p.add_argument("--output_dir", type=str, default="/tmp/internvl_cls")

    p.add_argument("--arch", type=str, default="fusion", choices=["fusion", "vit"], help="Classifier architecture")
    p.add_argument("--pool", type=str, default="cls", choices=["cls", "mean"], help="ViT baseline pooling")

    p.add_argument("--num_labels", type=int, default=9)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--log_every", type=int, default=20)

    p.add_argument("--amp", action="store_true")
    p.add_argument("--min_tiles", type=int, default=1)
    p.add_argument("--max_tiles", type=int, default=6)
    p.add_argument("--use_thumbnail", action="store_true")

    # shrink encoder
    p.add_argument("--hidden_size", type=int, default=None)
    p.add_argument("--intermediate_size", type=int, default=None)
    p.add_argument("--num_layers", type=int, default=None)
    p.add_argument("--num_heads", type=int, default=None)

    # wandb
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="internvl-classifier")
    p.add_argument("--run_name", type=str, default="")

    # validation split
    p.add_argument("--val_split", type=float, default=0.0, help="If > 0 and --val_data not provided, split this fraction from training as validation")
    p.add_argument("--seed", type=int, default=42, help="Seed for validation split when --val_split > 0")

    args = p.parse_args()
    train(args) 