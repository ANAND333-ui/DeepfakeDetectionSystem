"""
Final held-out test set evaluation.
Run this ONCE, after model selection is done via val — this is your honest,
un-tuned final number.

Usage:
    python evaluate_test.py
    python evaluate_test.py --dataset-root ~/datasets/ffpp_processed_f2f --checkpoint-dir ./checkpoints_f2f
"""

import json
import argparse
import statistics
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# NOTE: train_baseline's own --dataset-root/--checkpoint-dir args are parsed
# via parse_known_args, so passing the same flags to this script also
# correctly sets DATASET_ROOT/CHECKPOINT_DIR when train_baseline is imported.
from train_baseline import FrameDataset, build_transforms, DATASET_ROOT, CHECKPOINT_DIR, DEVICE, NUM_WORKERS

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--checkpoint-path", type=str, default=None,
                      help="Defaults to <checkpoint-dir>/best_model.pt")
_args, _ = _parser.parse_known_args()

CHECKPOINT_PATH = Path(_args.checkpoint_path) if _args.checkpoint_path else CHECKPOINT_DIR / "best_model.pt"
BATCH_SIZE = 32  # match whatever worked during training; doesn't need auto-detect for eval-only


def build_model_for_eval():
    model = efficientnet_b0(weights=None)  # no need for pretrained weights, we're loading trained ones
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model


def evaluate(model, loader):
    total_correct = 0
    total_samples = 0
    video_preds = defaultdict(list)
    video_true = {}
    all_confidences = []

    # confusion matrix counts: [true][pred]
    confusion = defaultdict(lambda: defaultdict(int))       # frame-level
    video_confusion = defaultdict(lambda: defaultdict(int)) # video-level

    with torch.no_grad():
        for imgs, labels, video_ids in loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs).squeeze(1)
            probs = torch.sigmoid(logits).cpu()
            preds = (probs >= 0.5).long()

            total_correct += (preds == labels).sum().item()
            total_samples += imgs.size(0)
            all_confidences.extend(probs.tolist())

            for vid, pred, true_label, conf in zip(video_ids, preds.tolist(), labels.tolist(), probs.tolist()):
                video_preds[vid].append(pred)
                video_true[vid] = true_label
                confusion[true_label][pred] += 1

    frame_acc = total_correct / total_samples

    video_correct = 0
    for vid, preds_list in video_preds.items():
        majority = 1 if sum(preds_list) >= (len(preds_list) / 2) else 0
        video_confusion[video_true[vid]][majority] += 1
        if majority == video_true[vid]:
            video_correct += 1
    video_acc = video_correct / len(video_preds)

    conf_mean = statistics.mean(all_confidences)
    conf_stdev = statistics.stdev(all_confidences) if len(all_confidences) > 1 else 0.0

    return {
        "frame_acc": frame_acc,
        "video_acc": video_acc,
        "num_videos": len(video_preds),
        "confidence_mean": conf_mean,
        "confidence_stdev": conf_stdev,
        "frame_confusion": {str(k): dict(v) for k, v in confusion.items()},
        "video_confusion": {str(k): dict(v) for k, v in video_confusion.items()},
    }


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {CHECKPOINT_PATH}. Run train_baseline.py first."
        )

    _, eval_transform = build_transforms()
    test_ds = FrameDataset(DATASET_ROOT, "test", eval_transform)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))

    model = build_model_for_eval()
    results = evaluate(model, test_loader)

    print("\n=== FINAL TEST SET RESULTS (touch once, do not tune against this) ===")
    print(f"Frame-level accuracy: {results['frame_acc']:.4f}")
    print(f"Video-level accuracy (majority vote): {results['video_acc']:.4f}")
    print(f"Num test videos: {results['num_videos']}")
    print(f"Confidence mean/stdev: {results['confidence_mean']:.3f} / {results['confidence_stdev']:.3f}")
    print(f"\nFrame-level confusion (true -> pred counts): {results['frame_confusion']}")
    print(f"Video-level confusion (true -> pred counts): {results['video_confusion']}")

    out_path = CHECKPOINT_DIR / "test_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
