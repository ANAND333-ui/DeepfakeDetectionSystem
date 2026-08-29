"""
Frame-level EfficientNet-B0 baseline for deepfake detection.
No temporal modeling yet — goal is to verify the CNN half actually learns
something before adding a GRU on top.

Usage:
    python train_baseline.py
    python train_baseline.py --dataset-root ~/datasets/ffpp_processed_f2f --checkpoint-dir ./checkpoints_f2f

Expects data organized as:
    DATASET_ROOT/train/real/<video_id>/frame_NNN.jpg
    DATASET_ROOT/train/fake/<video_id>/frame_NNN.jpg
    DATASET_ROOT/val/real/...
    DATASET_ROOT/val/fake/...
    DATASET_ROOT/test/real/...
    DATASET_ROOT/test/fake/...
"""

import os
import json
import time
import argparse
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Defaults match the original Deepfakes run. Override via --dataset-root /
# --checkpoint-dir on the command line (e.g. for a different manipulation
# method) without editing this file.
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--dataset-root", type=str,
                      default=str(Path.home() / "datasets" / "ffpp_processed"))
_parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
_args, _ = _parser.parse_known_args()

DATASET_ROOT = Path(_args.dataset_root)
CHECKPOINT_DIR = Path(_args.checkpoint_dir)
CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_EPOCHS = 8
LR = 1e-4
IMG_SIZE = 224
NUM_WORKERS = 4
PATIENCE = 3  # early stopping

CANDIDATE_BATCH_SIZES = [64, 32, 16, 8]  # tried in order until one fits in memory


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class FrameDataset(Dataset):
    """
    Each sample is a single frame. Label 0 = real, 1 = fake.
    Also records video_id so we can aggregate to video-level accuracy later.
    """

    def __init__(self, root: Path, split: str, transform):
        self.transform = transform
        self.samples = []  # (filepath, label, video_id)

        for label_name, label in [("real", 0), ("fake", 1)]:
            class_dir = root / split / label_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Expected directory not found: {class_dir}")
            for video_dir in sorted(class_dir.iterdir()):
                if not video_dir.is_dir():
                    continue
                video_id = video_dir.name
                for frame_path in sorted(video_dir.glob("*.jpg")):
                    self.samples.append((frame_path, label, video_id))

        if len(self.samples) == 0:
            raise RuntimeError(f"No frames found under {root / split}. Check DATASET_ROOT.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, video_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, label, video_id

    def class_counts(self):
        counts = defaultdict(int)
        for _, label, _ in self.samples:
            counts[label] += 1
        return dict(counts)


def build_transforms():
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    base_transform = weights.transforms()  # correct normalization for pretrained weights

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomRotation(degrees=5),
        base_transform,
    ])

    eval_transform = transforms.Compose([
        base_transform,
    ])

    return train_transform, eval_transform


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model():
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)  # single logit, binary
    return model.to(DEVICE)


# ---------------------------------------------------------------------------
# Batch size auto-detection
# ---------------------------------------------------------------------------
def find_working_batch_size(train_dataset, model_fn):
    """
    Tries batch sizes from largest to smallest, doing one dummy forward+backward
    pass, and returns the first one that doesn't OOM.
    """
    for bs in CANDIDATE_BATCH_SIZES:
        try:
            print(f"Trying batch size {bs}...")
            model = model_fn()
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
            criterion = nn.BCEWithLogitsLoss()

            loader = DataLoader(train_dataset, batch_size=bs, shuffle=True,
                                 num_workers=0)  # 0 workers for this quick test
            imgs, labels, _ = next(iter(loader))
            imgs, labels = imgs.to(DEVICE), labels.float().to(DEVICE)

            optimizer.zero_grad()
            out = model(imgs).squeeze(1)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            del model, optimizer, imgs, labels, out, loss
            torch.cuda.empty_cache() if DEVICE == "cuda" else None
            print(f"Batch size {bs} works.")
            return bs
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"Batch size {bs} OOM'd, trying smaller...")
                torch.cuda.empty_cache() if DEVICE == "cuda" else None
                continue
            else:
                raise
    raise RuntimeError("Could not find a working batch size even at the smallest candidate.")


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------
def compute_class_weights(counts):
    """
    counts: dict {0: n_real, 1: n_fake}
    Returns pos_weight for BCEWithLogitsLoss such that the minority class
    is upweighted. pos_weight = n_neg / n_pos (class 1 = fake = "positive").
    """
    n_real = counts.get(0, 0)
    n_fake = counts.get(1, 0)
    if n_fake == 0:
        return torch.tensor(1.0)
    pos_weight = n_real / n_fake
    return torch.tensor(pos_weight)


def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # For video-level aggregation
    video_preds = defaultdict(list)   # video_id -> list of predicted labels (0/1) per frame
    video_true = {}                   # video_id -> true label
    all_confidences = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for imgs, labels, video_ids in loader:
            imgs = imgs.to(DEVICE)
            labels_f = labels.float().to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            logits = model(imgs).squeeze(1)
            loss = criterion(logits, labels_f)

            if is_train:
                loss.backward()
                optimizer.step()

            probs = torch.sigmoid(logits).detach()
            preds = (probs >= 0.5).long().cpu()

            total_loss += loss.item() * imgs.size(0)
            total_correct += (preds == labels).sum().item()
            total_samples += imgs.size(0)

            all_confidences.extend(probs.cpu().tolist())

            for vid, pred, true_label in zip(video_ids, preds.tolist(), labels.tolist()):
                video_preds[vid].append(pred)
                video_true[vid] = true_label

    avg_loss = total_loss / total_samples
    frame_acc = total_correct / total_samples

    # Video-level majority vote
    video_correct = 0
    for vid, preds_list in video_preds.items():
        majority = 1 if sum(preds_list) >= (len(preds_list) / 2) else 0
        if majority == video_true[vid]:
            video_correct += 1
    video_acc = video_correct / len(video_preds)

    # Confidence distribution diagnostics — this is the key thing that was
    # missing last time. If the model is broken, you'll see confidences
    # clustered tightly around 0.5 regardless of true label.
    import statistics
    conf_mean = statistics.mean(all_confidences)
    conf_stdev = statistics.stdev(all_confidences) if len(all_confidences) > 1 else 0.0

    return {
        "loss": avg_loss,
        "frame_acc": frame_acc,
        "video_acc": video_acc,
        "confidence_mean": conf_mean,
        "confidence_stdev": conf_stdev,
        "num_videos": len(video_preds),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    train_transform, eval_transform = build_transforms()

    train_ds = FrameDataset(DATASET_ROOT, "train", train_transform)
    val_ds = FrameDataset(DATASET_ROOT, "val", eval_transform)

    train_counts = train_ds.class_counts()
    val_counts = val_ds.class_counts()
    print(f"Train frame counts: real={train_counts.get(0,0)}, fake={train_counts.get(1,0)}")
    print(f"Val frame counts:   real={val_counts.get(0,0)}, fake={val_counts.get(1,0)}")

    imbalance_ratio = max(train_counts.values()) / min(train_counts.values())
    if imbalance_ratio > 1.5:
        print(f"WARNING: train frame counts are imbalanced (ratio {imbalance_ratio:.2f}). "
              f"Using weighted loss to compensate.")

    pos_weight = compute_class_weights(train_counts).to(DEVICE)
    print(f"Using pos_weight={pos_weight.item():.3f} for BCEWithLogitsLoss")

    batch_size = find_working_batch_size(train_ds, build_model)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))

    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        train_metrics = run_epoch(model, train_loader, criterion, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer=None)
        elapsed = time.time() - t0

        print(f"\nEpoch {epoch}/{NUM_EPOCHS} ({elapsed:.1f}s)")
        print(f"  Train: loss={train_metrics['loss']:.4f} "
              f"frame_acc={train_metrics['frame_acc']:.4f} "
              f"video_acc={train_metrics['video_acc']:.4f}")
        print(f"  Val:   loss={val_metrics['loss']:.4f} "
              f"frame_acc={val_metrics['frame_acc']:.4f} "
              f"video_acc={val_metrics['video_acc']:.4f} "
              f"conf_mean={val_metrics['confidence_mean']:.3f} "
              f"conf_stdev={val_metrics['confidence_stdev']:.3f}")

        if val_metrics["confidence_stdev"] < 0.05:
            print("  WARNING: validation confidence stdev is very low — model may be "
                  "collapsing to a near-constant prediction. Check this before trusting accuracy.")

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            epochs_no_improve = 0
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best_model.pt")
            print("  -> New best model saved.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"  Early stopping: no val improvement for {PATIENCE} epochs.")
                break

    with open(CHECKPOINT_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\nDone. Best model + training history saved in ./checkpoints/")


if __name__ == "__main__":
    main()
