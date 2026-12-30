# Botanical Species Classifier & Grad-CAM

An interactive PyTorch computer vision web application that classifies **102 real-world flower species** using a fine-tuned **`MobileNetV2`** transfer learning model, complete with **RGB Grad-CAM explainability**, horizontal-flip **Test-Time Augmentation (TTA)**, and live session accuracy tracking.

## Key Features

- **Two-Stage Transfer Learning:** Fine-tuned `MobileNetV2` (`IMAGENET1K_V2`) on Oxford **Flowers102** (`224 × 224` RGB), reaching **89.85% Top-1** and **97.06% Top-5** accuracy across all **6,149** untouched test images.
- **RGB Grad-CAM & Pipeline X-Ray:** Hooks into the final `MobileNetV2` feature volume (`1280 × 7 × 7`) to display Original → `224×224` Center Crop → Raw Grad-CAM → Overlay side-by-side for any of the Top-5 predicted species, with an adjustable overlay slider.
- **Horizontal-Flip TTA Toggle:** Averages predictions across the original photo and its horizontal mirror to smooth viewpoint variation, showing the exact confidence delta vs. single-view inference.
- **Flexible Photo Input:** Supports EXIF-corrected image uploads (PNG/JPG/WebP), live camera capture, and a one-click Demo Gallery (via `samples/`).
- **Session History & 102-Species Explorer:** Logs predictions with **Mark Correct** / **Flag Error** controls, inline ground-truth editing, live real-world accuracy tracking, CSV export, and a searchable 102-class reference table.

## Model & Training Pipeline (`train.py`)

- **Dataset Split:** Official Oxford `Flowers102` — combined `train` + `val` (`2,040` images, 20/class) for training while keeping the `6,149`-image `test` split strictly held out.
- **Stage 1 (Head Warmup — 5 epochs):** Froze `model.features` (BatchNorm pinned to `.eval()`) and trained the new `Dropout(0.3) → Linear(1280 → 102)` head with `AdamW(lr=3e-3)`.
- **Stage 2 (Fine-Tuning — 10 epochs):** Unfroze `features[14:]` with differential learning rates (`1e-4` backbone / `6e-4` head), `CosineAnnealingLR`, and `CrossEntropyLoss(label_smoothing=0.1)`.
- **Evaluation:** `89.85%` Test Top-1 | `97.06%` Test Top-5 (`flowers_mobilenetv2.pth`, ~9.4 MB).

## Project Structure

```text
flowers-mobilenetv2/
├── .streamlit/
│   └── config.toml             # Custom Streamlit theme
├── .gitignore                  # Excludes venv/ and downloaded data/
├── app.py                      # Streamlit inference, Grad-CAM & evaluation app
├── train.py                    # Two-stage MobileNetV2 fine-tuning script
├── flowers_mobilenetv2.pth     # Saved PyTorch weights & metadata
├── samples/                    # Optional demo gallery images
├── requirements.txt            # Production UI dependencies
└── README.md                   # Project documentation