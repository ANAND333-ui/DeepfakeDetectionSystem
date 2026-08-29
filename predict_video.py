"""
Deepfake Detection - Single Video Inference
=============================================
Takes a single video file, extracts frames, detects+crops faces (same
pipeline as preprocess.py), runs each frame through the trained
EfficientNet-B0 model, and aggregates via majority vote to a final
real/fake verdict.

This uses the Stage 1 CNN-only model (no GRU) -- our own shuffle-test
ablation showed the GRU added no measurable temporal benefit, so the
simpler, equally-accurate CNN + majority-vote approach is what's deployed.

Usage:
    python predict_video.py --video path/to/video.mp4
    python predict_video.py --video path/to/video.mp4 --checkpoint ./checkpoints_f2f/best_model.pt
    python predict_video.py --video path/to/video.mp4 --frames 20 --show-frame-scores
"""

import argparse
from pathlib import Path

import cv2
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from facenet_pytorch import MTCNN
from PIL import Image

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--video", type=str, required=True, help="Path to the input video file")
parser.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pt",
                    help="Path to trained Stage 1 model checkpoint (best_model.pt)")
parser.add_argument("--frames", type=int, default=20, help="Number of evenly-spaced frames to sample")
parser.add_argument("--img-size", type=int, default=224, help="Must match training crop size")
parser.add_argument("--face-margin", type=float, default=0.3, help="Must match preprocessing margin used in training")
parser.add_argument("--threshold", type=float, default=0.5,
                    help="Per-frame probability threshold above which a frame is classified fake")
parser.add_argument("--min-faces-required", type=int, default=3,
                    help="Minimum number of frames with a detected face needed to produce a verdict")
parser.add_argument("--show-frame-scores", action="store_true",
                    help="Print the individual per-frame fake-probability scores")
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Frame extraction + face cropping (mirrors preprocess.py's logic exactly,
# so inference-time preprocessing matches what the model was trained on)
# ---------------------------------------------------------------------------
def sample_frame_indices(total_frames, n_samples):
    if total_frames <= n_samples:
        return list(range(total_frames))
    step = total_frames / n_samples
    return [int(i * step) for i in range(n_samples)]


def extract_faces_from_video(video_path: Path, mtcnn, n_frames: int):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Could not read any frames from {video_path} -- is this a valid video file?")

    indices = sample_frame_indices(total, n_frames)
    faces = []  # list of PIL Images (cropped faces)

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            face = mtcnn(frame_rgb)
        except Exception:
            face = None

        if face is None:
            continue

        face_np = face.permute(1, 2, 0).byte().numpy()
        faces.append(Image.fromarray(face_np))

    cap.release()
    return faces, len(indices)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(checkpoint_path: Path):
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)
    state_dict = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    return model


def build_eval_transform():
    # Must match the transform used during training/eval (train_baseline.py's
    # eval_transform) -- same normalization the model expects.
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    return weights.transforms()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    video_path = Path(args.video)
    checkpoint_path = Path(args.checkpoint)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            f"Pass --checkpoint pointing at a trained best_model.pt."
        )

    print(f"Using device: {DEVICE}")
    print(f"Loading model from: {checkpoint_path}")
    model = load_model(checkpoint_path)
    transform = build_eval_transform()

    print(f"Detecting faces in: {video_path}")
    mtcnn = MTCNN(
        image_size=args.img_size,
        margin=int(args.img_size * args.face_margin),
        keep_all=False,
        post_process=False,
        device=DEVICE,
    )
    faces, n_attempted = extract_faces_from_video(video_path, mtcnn, args.frames)

    print(f"Face detected in {len(faces)}/{n_attempted} sampled frames")

    if len(faces) < args.min_faces_required:
        print(f"\nRESULT: INCONCLUSIVE -- only {len(faces)} usable face frame(s) found "
              f"(need at least {args.min_faces_required}). "
              f"Try a clearer video, or lower --min-faces-required if you understand the risk "
              f"of a less reliable verdict.")
        return

    # Run each cropped face through the model
    probs = []
    with torch.no_grad():
        for face_img in faces:
            tensor = transform(face_img).unsqueeze(0).to(DEVICE)
            logit = model(tensor).squeeze()
            prob_fake = torch.sigmoid(logit).item()
            probs.append(prob_fake)

    if args.show_frame_scores:
        print("\nPer-frame fake-probability scores:")
        for i, p in enumerate(probs):
            print(f"  frame {i:02d}: {p:.3f} {'(fake)' if p >= args.threshold else '(real)'}")

    # Majority vote (same aggregation used and validated during evaluation)
    fake_votes = sum(1 for p in probs if p >= args.threshold)
    real_votes = len(probs) - fake_votes
    verdict = "FAKE" if fake_votes >= len(probs) / 2 else "REAL"

    avg_confidence = sum(probs) / len(probs)

    print(f"\n=== RESULT ===")
    print(f"Verdict: {verdict}")
    print(f"Frames voting fake: {fake_votes}/{len(probs)}")
    print(f"Frames voting real: {real_votes}/{len(probs)}")
    print(f"Average fake-probability across frames: {avg_confidence:.3f}")
    print(f"\nNote: this model was trained and validated on FaceForensics++ data. "
          f"Accuracy on videos from other sources (different compression, cameras, or "
          f"manipulation techniques) has not been tested and may be lower -- "
          f"see the shuffle-test/cross-dataset caveats discussed during development.")


if __name__ == "__main__":
    main()
