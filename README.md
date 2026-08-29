# Deepfake Detection (EfficientNet-B0 + BiGRU) on FaceForensics++

Frame-level deepfake detection using an EfficientNet-B0 classifier, with an optional
BiGRU temporal head evaluated on top of it. Includes a full ablation (frame-order
shuffle test) to check whether the temporal component actually contributes anything.

## Key finding

Across all manipulation methods tested (Deepfakes, Face2Face, NeuralTextures), the
frame-level CNN + majority vote outperformed or matched the CNN+BiGRU pipeline, and
shuffling frame order before evaluation did **not** meaningfully hurt Stage 2 accuracy.
This indicates the BiGRU is not learning genuine temporal structure here — it behaves
like an extra pooling layer over already-strong per-frame CNN features, and appears to
overfit given the small number of training videos relative to training frames.

**Conclusion:** for this dataset/setup, a plain frame-level CNN with majority voting is
sufficient; the BiGRU is kept in the repo for completeness and as a documented negative
result, not as the recommended inference path.

## Results

| Manipulation method | Stage 1 (CNN) video acc | Stage 2 (CNN+GRU) video acc | Shuffle-test video acc | Drop from shuffling |
|---|---|---|------------------------|---|
| Deepfakes | 97.67% | 98.00% | 98.00%                 | 0.00% |
| Face2Face | 99.00% | 99.00% | 98.67%                 | 0.33% (1 video) |
| NeuralTextures | 95.00% | 93.67% | 95.33%                 | -1.66% (accuracy *increased*) |

## Project structure

```
.
├── preprocess.py              # Frame extraction + face cropping (MTCNN) + train/val/test split
├── train_baseline.py          # Stage 1: frame-level EfficientNet-B0 classifier
├── evaluate_test.py           # Final evaluation of Stage 1 on held-out test set
├── train_stage2_gru.py        # Stage 2: BiGRU head on frozen Stage 1 CNN features
├── evaluate_stage2_test.py    # Final evaluation of Stage 2 (+ --shuffle ablation mode)
├── predict_video.py           # End-to-end inference: raw video in, real/fake prediction out
└── README.md
```

## Dependencies

- Python 3.11+
- [PyTorch](https://pytorch.org/) + `torchvision` (CUDA build recommended; tested on an RTX 3050 6GB laptop GPU)
- [`facenet-pytorch`](https://github.com/timesler/facenet-pytorch) (MTCNN face detection)
- `numpy`
- `opencv-python` (video frame reading)
- `scikit-learn` (metrics / confusion matrix)
- `tqdm` (progress bars)

Install:

```bash
conda create -n deepfake python=3.11
conda activate deepfake

# Install PyTorch first, matching your CUDA version — see https://pytorch.org/get-started/locally/
pip install torch torchvision

pip install facenet-pytorch opencv-python numpy scikit-learn tqdm
```

> Note: on small VRAM GPUs (e.g. 6GB), `train_baseline.py` auto-detects a safe batch
> size by backing off on CUDA OOM (e.g. 64 → 32), so no manual tuning is required.

## Dataset setup

Expects a [FaceForensics++](https://github.com/ondyari/FaceForensics) download laid
out with one top-level folder per source/manipulation method, e.g.:

```
FaceForensics++_C23/
├── original/
├── Deepfakes/
├── Face2Face/
├── FaceSwap/
├── FaceShifter/
├── NeuralTextures/
└── DeepFakeDetection/
```

Real videos always come from `original/`; fake videos come from whichever
manipulation-method folder you point `--fake-dir` at. There is no separate label file —
the folder a video lives in **is** its label.

## Usage

### 1. Preprocess (extract + crop faces, split train/val/test)

```bash
python preprocess.py \
  --real-dir /path/to/FaceForensics++_C23/original \
  --fake-dir /path/to/FaceForensics++_C23/NeuralTextures \
  --output-root ./datasets/ffpp_processed_nt
```

Run once per manipulation method you want to train/evaluate on, using a different
`--output-root` each time so splits don't overwrite each other. Samples ~20 evenly
spaced frames per video, detects/crops faces to 224×224 via MTCNN, and splits at the
**video level** (70/15/15) to prevent frame leakage across splits. Logs any videos with
poor face-detection rates for manual review.

### 2. Train Stage 1 (frame-level CNN)

```bash
python train_baseline.py \
  --dataset-root ./datasets/ffpp_processed_nt \
  --checkpoint-dir ./checkpoints_nt
```

Class-weighted loss, auto batch-size backoff on OOM, early stopping + best-checkpoint
saving on val loss. Logs frame-level accuracy, video-level (majority vote) accuracy,
and confidence mean/stdev every epoch — watch the confidence stdev in particular; a
collapse toward ~0 with mean stuck near 0.5 is the signature of the class-imbalance
failure mode this pipeline was built to catch.

### 3. Evaluate Stage 1 on the test set (run once)

```bash
python evaluate_test.py \
  --dataset-root ./datasets/ffpp_processed_nt \
  --checkpoint-dir ./checkpoints_nt
```

Reports frame/video accuracy, confidence stats, and confusion matrix. Results saved to
`<checkpoint-dir>/test_results.json`.

### 4. Train Stage 2 (BiGRU on frozen Stage 1 features)

```bash
python train_stage2_gru.py \
  --dataset-root ./datasets/ffpp_processed_nt \
  --stage1-checkpoint ./checkpoints_nt/best_model.pt \
  --checkpoint-dir ./checkpoints_stage2_nt
```

Only the GRU head trains; the CNN backbone stays frozen. Handles variable-length
sequences (videos with fewer detected faces) via padding + masking.

### 5. Evaluate Stage 2 (+ shuffle ablation)

```bash
# Normal evaluation, frames in true temporal order
python evaluate_stage2_test.py \
  --dataset-root ./datasets/ffpp_processed_nt \
  --stage1-checkpoint ./checkpoints_nt/best_model.pt \
  --stage2-checkpoint ./checkpoints_stage2_nt/best_gru.pt

# Shuffle ablation: scrambles frame order per video before evaluating.
# If accuracy doesn't drop, the GRU isn't actually using temporal order.
python evaluate_stage2_test.py --shuffle \
  --dataset-root ./datasets/ffpp_processed_nt \
  --stage1-checkpoint ./checkpoints_nt/best_model.pt \
  --stage2-checkpoint ./checkpoints_stage2_nt/best_gru.pt
```

### 6. Predict on a single video (end-to-end inference)

```bash
python predict_video.py \
  --video path/to/some_video.mp4 \
  --checkpoint ./checkpoints_f2f/best_model.pt
```

Runs the same preprocessing pipeline (face detection/cropping) on the input video
internally, then classifies it as **real** or **fake** using the given Stage 1
checkpoint — no separate preprocessing step required for single-video inference.

## Notes / limitations

- Reported test accuracies (95–99%) are on FaceForensics++ c23 compression; this is a
  relatively easy setting for CNN-based detectors. Accuracy is expected to be lower on
  raw/uncompressed or heavily compressed (c40) video, and on manipulation types or
  generators not seen during training.
