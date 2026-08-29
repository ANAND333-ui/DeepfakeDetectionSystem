"""
Stage 2 - CNN + BiGRU deepfake detector.

Uses the Stage 1 EfficientNet-B0 (frozen, loaded from checkpoints/best_model.pt)
purely as a per-frame feature extractor. Each video becomes a sequence of
per-frame feature vectors (in temporal order), fed into a BiGRU, and the
video is classified as a single unit (not per-frame + majority vote anymore --
the GRU itself sees the whole sequence and makes one video-level prediction).

Usage:
    python train_stage2_gru.py
    python train_stage2_gru.py --dataset-root ~/datasets/ffpp_processed_f2f \
        --stage1-checkpoint ./checkpoints_f2f/best_model.pt \
        --checkpoint-dir ./checkpoints_stage2_f2f

Requires: best_model.pt from train_baseline.py (Stage 1) already trained.
"""

import json
import time
import argparse
import statistics
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b0
from PIL import Image

# NOTE: train_baseline parses its own --dataset-root/--checkpoint-dir via
# parse_known_args, so passing --dataset-root here also correctly repoints
# DATASET_ROOT for this script.
from train_baseline import DATASET_ROOT, DEVICE, build_transforms, CHECKPOINT_DIR as _STAGE1_DIR

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--stage1-checkpoint", type=str, default=None,
                      help="Defaults to <stage1 checkpoint-dir>/best_model.pt")
_parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints_stage2",
                      help="Where to save Stage 2 (GRU) checkpoints")
_args, _ = _parser.parse_known_args()

STAGE1_CHECKPOINT = Path(_args.stage1_checkpoint) if _args.stage1_checkpoint else _STAGE1_DIR / "best_model.pt"
CHECKPOINT_DIR = Path(_args.checkpoint_dir)
CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)

FEATURE_DIM = 1280          # EfficientNet-B0's pooled feature size before classifier head
GRU_HIDDEN_SIZE = 128
GRU_LAYERS = 1
GRU_DROPOUT = 0.3

NUM_EPOCHS = 15
LR = 1e-3                   # only training the GRU head, can afford a higher LR than fine-tuning
BATCH_SIZE = 4              # videos per batch (each "sample" is a full ~20-frame sequence)
NUM_WORKERS = 2
PATIENCE = 4


# ---------------------------------------------------------------------------
# Dataset: one sample = one video's full ordered frame sequence
# ---------------------------------------------------------------------------
class VideoSequenceDataset(Dataset):
    def __init__(self, root: Path, split: str, transform):
        self.transform = transform
        self.videos = []  # list of (list_of_frame_paths, label, video_id)

        for label_name, label in [("real", 0), ("fake", 1)]:
            class_dir = root / split / label_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Expected directory not found: {class_dir}")
            for video_dir in sorted(class_dir.iterdir()):
                if not video_dir.is_dir():
                    continue
                frame_paths = sorted(video_dir.glob("*.jpg"))  # frame_000, frame_001... natural order
                if len(frame_paths) == 0:
                    continue
                self.videos.append((frame_paths, label, video_dir.name))

        if len(self.videos) == 0:
            raise RuntimeError(f"No videos found under {root / split}.")

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        frame_paths, label, video_id = self.videos[idx]
        frames = []
        for p in frame_paths:
            img = Image.open(p).convert("RGB")
            img = self.transform(img)
            frames.append(img)
        frames = torch.stack(frames)  # (seq_len, C, H, W)
        return frames, label, video_id


def collate_variable_length(batch):
    """
    Videos may have slightly different frame counts (some frames dropped during
    face detection). Pad to the max length in the batch and return a mask so
    the GRU/loss ignore padded positions.
    """
    sequences, labels, video_ids = zip(*batch)
    lengths = [s.shape[0] for s in sequences]
    max_len = max(lengths)
    c, h, w = sequences[0].shape[1:]

    padded = torch.zeros(len(sequences), max_len, c, h, w)
    mask = torch.zeros(len(sequences), max_len, dtype=torch.bool)
    for i, seq in enumerate(sequences):
        padded[i, :seq.shape[0]] = seq
        mask[i, :seq.shape[0]] = True

    labels = torch.tensor(labels, dtype=torch.float)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return padded, mask, lengths, labels, video_ids


# ---------------------------------------------------------------------------
# Model: frozen CNN feature extractor + BiGRU classifier
# ---------------------------------------------------------------------------
class CNNFeatureExtractor(nn.Module):
    """Wraps EfficientNet-B0 up to (and including) the pooled feature vector,
    dropping the original classifier head. Loads Stage 1 trained weights."""

    def __init__(self, checkpoint_path: Path):
        super().__init__()
        base = efficientnet_b0(weights=None)
        in_features = base.classifier[1].in_features
        base.classifier[1] = nn.Linear(in_features, 1)  # must match Stage 1 shape to load weights
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        base.load_state_dict(state_dict)

        self.features = base.features
        self.avgpool = base.avgpool
        # classifier head intentionally dropped -- we only want pooled features

        for p in self.parameters():
            p.requires_grad = False  # frozen

    def forward(self, x):
        # x: (N, C, H, W) -> (N, FEATURE_DIM)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class GRUClassifier(nn.Module):
    def __init__(self, feature_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, 1)  # *2 for bidirectional

    def forward(self, features, lengths):
        # features: (B, T, feature_dim), lengths: (B,)
        packed = nn.utils.rnn.pack_padded_sequence(
            features, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.gru(packed)
        # h_n: (num_layers*2, B, hidden_size) -- take last layer's fwd+bwd hidden states
        h_fwd = h_n[-2]
        h_bwd = h_n[-1]
        h = torch.cat([h_fwd, h_bwd], dim=1)  # (B, hidden_size*2)
        h = self.dropout(h)
        logit = self.classifier(h).squeeze(1)
        return logit


class DeepfakeGRUModel(nn.Module):
    def __init__(self, cnn_checkpoint):
        super().__init__()
        self.cnn = CNNFeatureExtractor(cnn_checkpoint)
        self.gru_classifier = GRUClassifier(FEATURE_DIM, GRU_HIDDEN_SIZE, GRU_LAYERS, GRU_DROPOUT)

    def forward(self, frames, mask, lengths):
        # frames: (B, T, C, H, W)
        B, T, C, H, W = frames.shape
        flat = frames.view(B * T, C, H, W)

        # CNN is frozen -- no need to track gradients through it
        with torch.no_grad():
            feats = self.cnn(flat)  # (B*T, FEATURE_DIM)

        feats = feats.view(B, T, -1)
        logit = self.gru_classifier(feats, lengths)
        return logit


# ---------------------------------------------------------------------------
# Train / eval loop
# ---------------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    # keep frozen CNN in eval mode regardless (matters for BatchNorm)
    model.cnn.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_confidences = []
    confusion = defaultdict(lambda: defaultdict(int))

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for frames, mask, lengths, labels, video_ids in loader:
            frames = frames.to(DEVICE)
            labels = labels.to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            logits = model(frames, mask, lengths)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            probs = torch.sigmoid(logits).detach()
            preds = (probs >= 0.5).long()

            total_loss += loss.item() * frames.size(0)
            total_correct += (preds == labels.long()).sum().item()
            total_samples += frames.size(0)
            all_confidences.extend(probs.cpu().tolist())

            for true_l, pred_l in zip(labels.long().cpu().tolist(), preds.cpu().tolist()):
                confusion[true_l][pred_l] += 1

    avg_loss = total_loss / total_samples
    acc = total_correct / total_samples
    conf_mean = statistics.mean(all_confidences)
    conf_stdev = statistics.stdev(all_confidences) if len(all_confidences) > 1 else 0.0

    return {
        "loss": avg_loss,
        "video_acc": acc,
        "confidence_mean": conf_mean,
        "confidence_stdev": conf_stdev,
        "confusion": {str(k): dict(v) for k, v in confusion.items()},
    }


def main():
    if not STAGE1_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Stage 1 checkpoint not found at {STAGE1_CHECKPOINT}. Run train_baseline.py first."
        )

    _, eval_transform = build_transforms()
    # Note: using eval_transform (no augmentation) for GRU stage train too --
    # augmenting frames independently would break temporal consistency the
    # GRU is supposed to learn from. If overfitting shows up, revisit this.
    train_ds = VideoSequenceDataset(DATASET_ROOT, "train", eval_transform)
    val_ds = VideoSequenceDataset(DATASET_ROOT, "val", eval_transform)

    print(f"Train videos: {len(train_ds)}, Val videos: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=NUM_WORKERS, collate_fn=collate_variable_length,
                               pin_memory=(DEVICE == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, collate_fn=collate_variable_length,
                             pin_memory=(DEVICE == "cuda"))

    model = DeepfakeGRUModel(STAGE1_CHECKPOINT).to(DEVICE)

    # Only the GRU classifier has trainable params (CNN is frozen)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        train_metrics = run_epoch(model, train_loader, criterion, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer=None)
        elapsed = time.time() - t0

        print(f"\nEpoch {epoch}/{NUM_EPOCHS} ({elapsed:.1f}s)")
        print(f"  Train: loss={train_metrics['loss']:.4f} video_acc={train_metrics['video_acc']:.4f}")
        print(f"  Val:   loss={val_metrics['loss']:.4f} video_acc={val_metrics['video_acc']:.4f} "
              f"conf_mean={val_metrics['confidence_mean']:.3f} conf_stdev={val_metrics['confidence_stdev']:.3f}")

        if val_metrics["confidence_stdev"] < 0.05:
            print("  WARNING: val confidence stdev very low -- possible collapse, inspect before trusting.")

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            epochs_no_improve = 0
            torch.save(model.gru_classifier.state_dict(), CHECKPOINT_DIR / "best_gru.pt")
            print("  -> New best GRU checkpoint saved.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"  Early stopping: no val improvement for {PATIENCE} epochs.")
                break

    with open(CHECKPOINT_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\nDone. Best GRU classifier head saved in ./checkpoints_stage2/")
    print("(CNN backbone weights are unchanged from Stage 1 -- best_model.pt is reused, not re-saved.)")


if __name__ == "__main__":
    main()
