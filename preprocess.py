"""
Deepfake Detection - Preprocessing Script
==========================================
Extracts frames from FaceForensics++ videos, detects & crops faces (MTCNN),
and organizes them into train/val/test splits done at the VIDEO level
(to avoid frame-leakage between splits).

Usage:
    python preprocess.py
    python preprocess.py --fake-dir Face2Face --output-root ~/Ecstacy/python/deepfake/datasets/ffpp_processed_f2f

    # Full list of overridable options:
    python preprocess.py --help
"""

import os
import cv2
import random
import json
import argparse
from pathlib import Path
from tqdm import tqdm
from facenet_pytorch import MTCNN
import torch

# ============================================================
# CONFIG - defaults below match the original Deepfakes run.
# Override any of these via command-line flags instead of editing this file.
# ============================================================
_DEFAULT_DATASET_ROOT = Path.home() / "Ecstacy" / "python" / "deepfake" / "FaceForensics++_C23"
_DEFAULT_OUTPUT_ROOT = Path.home() / "Ecstacy" / "python" / "deepfake" / "datasets" / "ffpp_processed"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset-root", type=str, default=str(_DEFAULT_DATASET_ROOT),
                    help="Root folder containing FF++ manipulation-method subfolders (e.g. .../FaceForensics++_C23)")
parser.add_argument("--real-dir-name", type=str, default="original",
                    help="Subfolder name under dataset-root containing real videos")
parser.add_argument("--fake-dir", type=str, default="Deepfakes",
                    help="Subfolder name under dataset-root containing the fake videos for the "
                         "manipulation method being processed, e.g. Deepfakes, Face2Face, FaceSwap, NeuralTextures")
parser.add_argument("--output-root", type=str, default=str(_DEFAULT_OUTPUT_ROOT),
                    help="Where to write processed train/val/test frame folders. "
                         "Use a distinct path per manipulation method so runs don't overwrite each other.")
parser.add_argument("--frames-per-video", type=int, default=20)
parser.add_argument("--face-margin", type=float, default=0.3)
parser.add_argument("--img-size", type=int, default=224)
parser.add_argument("--train-split", type=float, default=0.70)
parser.add_argument("--val-split", type=float, default=0.15)
parser.add_argument("--min-face-success-rate", type=float, default=0.5,
                    help="Flag videos where fewer than this fraction of sampled frames had a detectable face")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

DATASET_ROOT = Path(args.dataset_root)
REAL_DIR = DATASET_ROOT / args.real_dir_name
FAKE_DIR = DATASET_ROOT / args.fake_dir

OUTPUT_ROOT = Path(args.output_root)

FRAMES_PER_VIDEO = args.frames_per_video
FACE_MARGIN = args.face_margin
IMG_SIZE = args.img_size
TRAIN_SPLIT = args.train_split
VAL_SPLIT = args.val_split
# TEST_SPLIT is the remainder (1 - TRAIN_SPLIT - VAL_SPLIT)

MIN_FACE_SUCCESS_RATE = args.min_face_success_rate

SEED = args.seed
# ============================================================

random.seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
print(f"Manipulation method: {args.fake_dir}")
print(f"Real videos from:    {REAL_DIR}")
print(f"Fake videos from:    {FAKE_DIR}")
print(f"Output to:           {OUTPUT_ROOT}")

mtcnn = MTCNN(
    image_size=IMG_SIZE,
    margin=int(IMG_SIZE * FACE_MARGIN),
    keep_all=False,          # only take the most confident face per frame
    post_process=False,      # we want raw uint8-ish images, not normalized tensors
    device=device,
)


def list_videos(folder: Path):
    return sorted([p for p in folder.glob("*.mp4")])


def split_videos(video_list, train_frac, val_frac):
    videos = video_list[:]
    random.shuffle(videos)
    n = len(videos)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = videos[:n_train]
    val = videos[n_train:n_train + n_val]
    test = videos[n_train + n_val:]
    return {"train": train, "val": val, "test": test}


def sample_frame_indices(total_frames, n_samples):
    if total_frames <= n_samples:
        return list(range(total_frames))
    step = total_frames / n_samples
    return [int(i * step) for i in range(n_samples)]


def extract_and_crop(video_path: Path, out_dir: Path):
    """Extract frames, detect+crop face, save as jpg. Returns (n_saved, n_attempted)."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0, 0

    indices = sample_frame_indices(total, FRAMES_PER_VIDEO)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    idx_set = set(indices)
    frame_no = 0
    target_pos = 0

    while target_pos < len(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, indices[target_pos])
        ret, frame = cap.read()
        target_pos += 1
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            face = mtcnn(frame_rgb)
        except Exception:
            face = None

        if face is None:
            continue

        # face is a tensor CxHxW in [0,255] roughly (post_process=False)
        face_np = face.permute(1, 2, 0).byte().numpy()
        face_bgr = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)
        out_path = out_dir / f"frame_{saved:03d}.jpg"
        cv2.imwrite(str(out_path), face_bgr)
        saved += 1

    cap.release()
    return saved, len(indices)


def process_split(videos, label, split_name, log):
    class_out = OUTPUT_ROOT / split_name / label
    for video_path in tqdm(videos, desc=f"{split_name}/{label}"):
        video_id = video_path.stem
        out_dir = class_out / video_id
        saved, attempted = extract_and_crop(video_path, out_dir)

        success_rate = saved / attempted if attempted else 0
        log["videos"].append({
            "video": str(video_path),
            "split": split_name,
            "label": label,
            "frames_saved": saved,
            "frames_attempted": attempted,
            "success_rate": round(success_rate, 3),
        })

        if success_rate < MIN_FACE_SUCCESS_RATE:
            log["flagged_low_success"].append(str(video_path))

        if saved == 0 and out_dir.exists() and not any(out_dir.iterdir()):
            out_dir.rmdir()


def main():
    real_videos = list_videos(REAL_DIR)
    fake_videos = list_videos(FAKE_DIR)

    print(f"Found {len(real_videos)} real videos, {len(fake_videos)} fake videos")
    if len(real_videos) == 0 or len(fake_videos) == 0:
        raise RuntimeError("No videos found - check --dataset-root / --real-dir-name / --fake-dir.")

    real_splits = split_videos(real_videos, TRAIN_SPLIT, VAL_SPLIT)
    fake_splits = split_videos(fake_videos, TRAIN_SPLIT, VAL_SPLIT)

    log = {
        "manipulation_method": args.fake_dir,
        "videos": [],
        "flagged_low_success": [],
    }

    for split_name in ["train", "val", "test"]:
        process_split(real_splits[split_name], "real", split_name, log)
        process_split(fake_splits[split_name], "fake", split_name, log)

    log_path = OUTPUT_ROOT / "preprocessing_log.json"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)

    print(f"\nDone. Log saved to {log_path}")
    print(f"Flagged {len(log['flagged_low_success'])} videos with low face-detection success rate.")
    print(f"Processed data at: {OUTPUT_ROOT}")

    # quick sanity summary
    for split_name in ["train", "val", "test"]:
        for label in ["real", "fake"]:
            d = OUTPUT_ROOT / split_name / label
            n_videos = len(list(d.glob("*"))) if d.exists() else 0
            print(f"  {split_name}/{label}: {n_videos} videos with extracted frames")


if __name__ == "__main__":
    main()
