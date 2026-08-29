"""
Stage 2 (CNN+GRU) final test set evaluation, with an optional frame-shuffle
diagnostic to check whether the GRU is actually using temporal order or just
pooling frame-level features.

Usage:
    python evaluate_stage2_test.py              # normal, in-order evaluation
    python evaluate_stage2_test.py --shuffle     # scrambles frame order per video

    # Pointed at a different method's checkpoints:
    python evaluate_stage2_test.py --dataset-root ~/datasets/ffpp_processed_f2f \
        --stage1-checkpoint ./checkpoints_f2f/best_model.pt \
        --stage2-checkpoint ./checkpoints_stage2_f2f/best_gru.pt

Compare the two accuracy numbers:
    - If shuffled accuracy is close to normal accuracy -> GRU isn't using
      temporal order in any meaningful way (it's acting like a pooling layer).
    - If shuffled accuracy drops noticeably -> GRU is genuinely relying on
      frame sequence/order, i.e. doing real temporal modeling.

Run BOTH modes on the SAME test set for a fair comparison.
"""

import argparse
import json
import random
import statistics
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train_baseline import DATASET_ROOT, DEVICE, build_transforms
from train_stage2_gru import (
    VideoSequenceDataset,
    collate_variable_length,
    DeepfakeGRUModel,
    STAGE1_CHECKPOINT,
    CHECKPOINT_DIR as _STAGE2_DIR,
)

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--stage2-checkpoint", type=str, default=None,
                      help="Defaults to <stage2 checkpoint-dir>/best_gru.pt")
_extra_args, _ = _parser.parse_known_args()

STAGE2_CHECKPOINT = Path(_extra_args.stage2_checkpoint) if _extra_args.stage2_checkpoint else _STAGE2_DIR / "best_gru.pt"
BATCH_SIZE = 4
NUM_WORKERS = 2
SEED = 42


class ShuffledVideoSequenceDataset(VideoSequenceDataset):
    """Same as VideoSequenceDataset but scrambles frame order per video.
    Used only as a diagnostic -- never for training."""

    def __getitem__(self, idx):
        frames, label, video_id = super().__getitem__(idx)
        perm = torch.randperm(frames.shape[0])
        frames = frames[perm]
        return frames, label, video_id


def load_full_model():
    model = DeepfakeGRUModel(STAGE1_CHECKPOINT).to(DEVICE)
    gru_state = torch.load(STAGE2_CHECKPOINT, map_location=DEVICE)
    model.gru_classifier.load_state_dict(gru_state)
    model.eval()
    return model


def evaluate(model, loader):
    total_correct = 0
    total_samples = 0
    all_confidences = []
    confusion = defaultdict(lambda: defaultdict(int))

    with torch.no_grad():
        for frames, mask, lengths, labels, video_ids in loader:
            frames = frames.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(frames, mask, lengths)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long()

            total_correct += (preds == labels.long()).sum().item()
            total_samples += frames.size(0)
            all_confidences.extend(probs.cpu().tolist())

            for true_l, pred_l in zip(labels.long().cpu().tolist(), preds.cpu().tolist()):
                confusion[true_l][pred_l] += 1

    acc = total_correct / total_samples
    conf_mean = statistics.mean(all_confidences)
    conf_stdev = statistics.stdev(all_confidences) if len(all_confidences) > 1 else 0.0

    return {
        "video_acc": acc,
        "num_videos": total_samples,
        "confidence_mean": conf_mean,
        "confidence_stdev": conf_stdev,
        "confusion": {str(k): dict(v) for k, v in confusion.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shuffle", action="store_true",
                         help="Scramble frame order per video (temporal-use diagnostic)")
    args, _ = parser.parse_known_args()

    random.seed(SEED)
    torch.manual_seed(SEED)

    if not STAGE1_CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing {STAGE1_CHECKPOINT} -- run train_baseline.py first.")
    if not STAGE2_CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing {STAGE2_CHECKPOINT} -- run train_stage2_gru.py first.")

    _, eval_transform = build_transforms()

    dataset_cls = ShuffledVideoSequenceDataset if args.shuffle else VideoSequenceDataset
    test_ds = dataset_cls(DATASET_ROOT, "test", eval_transform)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, collate_fn=collate_variable_length,
                              pin_memory=(DEVICE == "cuda"))

    model = load_full_model()
    results = evaluate(model, test_loader)

    mode_label = "SHUFFLED (frame order scrambled)" if args.shuffle else "NORMAL (in temporal order)"
    print(f"\n=== STAGE 2 TEST RESULTS -- {mode_label} ===")
    print(f"Video-level accuracy: {results['video_acc']:.4f}")
    print(f"Num test videos: {results['num_videos']}")
    print(f"Confidence mean/stdev: {results['confidence_mean']:.3f} / {results['confidence_stdev']:.3f}")
    print(f"Confusion (true -> pred counts): {results['confusion']}")

    out_name = "test_results_shuffled.json" if args.shuffle else "test_results.json"
    out_path = STAGE2_CHECKPOINT.parent / out_name
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
