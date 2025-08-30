import argparse
import random
import json
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, cast

import torch
from torch.utils.data import Dataset
from PIL import Image

from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from internvl.model.internvl_chat import InternVLChatConfig
from internvl.model.internvl_chat.modeling_internvl_classifier import InternVLClassifierModel
from internvl.model.internvl_chat.modeling_internvl_vit_classifier import InternVLVitOnlyClassifier
from internvl.train.dataset import build_transform, dynamic_preprocess
from internvl.train.constants import IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN


@dataclass
class Sample:
    image_path: str
    labels: List[int]
    split: Optional[str] = None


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
        self.transform = build_transform(
            is_train=is_train,
            input_size=image_size,
            pad2square=False,
            normalize_type=normalize_type,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = Image.open(s.image_path).convert("RGB")
        tiles = dynamic_preprocess(
            image,
            min_num=self.min_tiles,
            max_num=self.max_tiles,
            image_size=self.image_size,
            use_thumbnail=self.use_thumbnail,
        )
        pixel_values = torch.stack([self.transform(t) for t in tiles])
        labels = torch.zeros(self.num_labels, dtype=torch.float32)
        if len(s.labels) > 0:
            labels[s.labels] = 1.0
        return {
            "pixel_values": pixel_values,  # [T, 3, S, S]
            "labels": labels,              # [C]
            "num_tiles": pixel_values.shape[0],
        }


def make_collate_fn(arch: str, tokenizer: Optional[AutoTokenizer], num_image_token: Optional[int]):
    def collate_fn(batch):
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
            enc = tokenizer.__call__(prompts, padding=True, return_tensors="pt")  # type: ignore[attr-defined]
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]

        pixel_values = torch.cat(pixel_values_list, dim=0)
        labels = torch.stack(labels, dim=0)
        num_tiles_per_sample = torch.tensor(num_tiles_per_sample, dtype=torch.long)

        batch_out: Dict[str, Any] = {
            "pixel_values": pixel_values,
            "labels": labels,
        }
        if input_ids is not None:
            batch_out["input_ids"] = input_ids
            batch_out["attention_mask"] = attention_mask
        return batch_out

    return collate_fn


def compute_metrics_fn(eval_pred):
    predictions, labels = eval_pred
    if isinstance(predictions, (list, tuple)):
        predictions = predictions[0]
    logits = torch.tensor(predictions)
    labels_t = torch.tensor(labels)
    preds = (logits.sigmoid() > 0.5).float()
    acc_per_sample = (preds.eq(labels_t)).float().mean(dim=1)
    return {"accuracy": acc_per_sample.mean().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="OpenGVLab/InternVL3-1B")
    p.add_argument("--train_data", type=str, required=True, help="JSONL with fields: image (abs path), labels (list of ints), optional split")
    p.add_argument("--val_data", type=str, default="", help="optional JSONL for validation (ignored if 'split' exists in train_data)")
    p.add_argument("--output_dir", type=str, default="/tmp/internvl_cls")

    p.add_argument("--arch", type=str, default="fusion", choices=["fusion", "vit"], help="Classifier architecture")
    p.add_argument("--pool", type=str, default="cls", choices=["cls", "mean"], help="ViT baseline pooling")

    p.add_argument("--num_labels", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--log_every", type=int, default=50)

    p.add_argument("--amp", action="store_true")
    p.add_argument("--min_tiles", type=int, default=1)
    p.add_argument("--max_tiles", type=int, default=12)
    p.add_argument("--use_thumbnail", action="store_true")

    # shrink encoder
    p.add_argument("--hidden_size", type=int, default=None)
    p.add_argument("--intermediate_size", type=int, default=None)
    p.add_argument("--num_layers", type=int, default=None)
    p.add_argument("--num_heads", type=int, default=None)

    # wandb
    p.add_argument("--wandb", action="store_true", default=True)
    p.add_argument("--wandb_project", type=str, default="internvl-classifier")

    # validation split
    p.add_argument("--val_split", type=float, default=0.0, help="If > 0 and no dataset-native split, split this fraction from training as validation")
    p.add_argument("--seed", type=int, default=42, help="Seed for validation split when --val_split > 0")

    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Config and model
    config = cast(InternVLChatConfig, InternVLChatConfig.from_pretrained(args.model_name))
    config.num_labels = args.num_labels
    if args.hidden_size is not None:
        config.llm_config.hidden_size = args.hidden_size
    if args.intermediate_size is not None:
        config.llm_config.intermediate_size = args.intermediate_size
    if args.num_layers is not None:
        config.llm_config.num_hidden_layers = args.num_layers
    if args.num_heads is not None:
        config.llm_config.num_attention_heads = args.num_heads

    tokenizer = None
    if args.arch == "fusion":
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    image_size = config.force_image_size or config.vision_config.image_size

    def load_samples(path: str) -> List[Sample]:
        samples: List[Sample] = []
        with open(path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                samples.append(Sample(
                    image_path=obj["image"],
                    labels=list(map(int, obj["labels"])),
                    split=obj.get("split"),
                ))
        return samples

    train_samples = load_samples(args.train_data)

    # Dataset-native split: if any sample has a split field, use it
    has_native_split = any(s.split for s in train_samples)
    if has_native_split:
        train_subset = [s for s in train_samples if str(s.split).lower() in ("train", "tr")]
        val_subset = [s for s in train_samples if str(s.split).lower() in ("val", "valid", "validation")]
        # If there are test items but no explicit val, use them as validation
        if not val_subset:
            val_subset = [s for s in train_samples if str(s.split).lower() in ("test", "te")]
        train_samples, val_samples = train_subset, val_subset
    else:
        # Fallbacks: explicit val_data, then val_split
        val_samples = load_samples(args.val_data) if args.val_data else []
        if not val_samples and args.val_split > 0.0:
            rng = random.Random(args.seed)
            indices = list(range(len(train_samples)))
            rng.shuffle(indices)
            val_count = max(1, int(len(indices) * args.val_split))
            train_samples = [train_samples[i] for i in indices[val_count:]]
            val_samples = [train_samples[i] for i in indices[:val_count]]

    train_ds = MultiLabelImageDataset(
        train_samples, args.num_labels, image_size, args.min_tiles, args.max_tiles, args.use_thumbnail, is_train=True
    )
    val_ds = MultiLabelImageDataset(
        val_samples, args.num_labels, image_size, args.min_tiles, args.max_tiles, args.use_thumbnail, is_train=False
    ) if (has_native_split and len(val_samples) > 0) or (not has_native_split and len(val_samples) > 0) else None

    num_image_token = int((image_size // config.vision_config.patch_size) ** 2 * (config.downsample_ratio ** 2)) if args.arch == "fusion" else None

    data_collator = make_collate_fn(args.arch, tokenizer, num_image_token)

    # Model selection
    if args.arch == "fusion":
        model = InternVLClassifierModel(config=config, use_flash_attn=False)
        model.set_image_context_token_id(tokenizer, IMG_CONTEXT_TOKEN)
    else:
        model = InternVLVitOnlyClassifier(config=config, pool=args.pool, use_flash_attn=False)

    # Training args
    report_to = ["wandb"] if args.wandb else ["none"]
    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project, config=vars(args))

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.log_every,
        evaluation_strategy="epoch" if val_ds is not None else "no",
        save_strategy="epoch" if val_ds is not None else "no",
        load_best_model_at_end=True if val_ds is not None else False,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=args.amp,
        dataloader_num_workers=args.num_workers,
        report_to=report_to,
        remove_unused_columns=False,
    )

    def compute_metrics(eval_pred):
        try:
            return compute_metrics_fn(eval_pred)
        except Exception:
            return {}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if val_ds is not None else None,
        data_collator=data_collator,
        compute_metrics=compute_metrics if val_ds is not None else None,
    )

    # print(trainer.get_num_trainable_parameters())

    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main() 