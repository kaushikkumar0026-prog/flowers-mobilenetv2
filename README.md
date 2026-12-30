# Botanical Species Classifier & Grad-CAM
https://flowers-mobilenetv2-1.onrender.com/

An interactive PyTorch computer vision web app classifying **102 real-world flower species** using a fine-tuned **`MobileNetV2`** transfer learning model, complete with **RGB Grad-CAM explainability**, horizontal-flip **Test-Time Augmentation (TTA)**, and live session accuracy tracking.

## Key Features

- **Two-Stage Transfer Learning:** Fine-tuned `MobileNetV2` (`IMAGENET1K_V2`) on Oxford **Flowers102** (`224 × 224` RGB), reaching **89.85% Top-1** and **97.06% Top-5** accuracy across all **6,149** untouched test images.
- **RGB Grad-CAM & Pipeline X-Ray:** Hooks into the final `MobileNetV2` feature volume (`1280 × 7 × 7`) to show Original → `224×224` Center Crop → Raw Grad-CAM → Overlay side-by-side for any of the Top-5 predicted species.
- **Horizontal-Flip TTA Toggle:** Averages predictions across the original photo and its horizontal mirror to smooth viewpoint variation and display the confidence delta.
- **Flexible Input & Session Evaluation:** Supports EXIF-corrected image uploads, live camera capture, a Demo Gallery (`samples/`), Mark Correct / Flag Error logging, CSV export, and a searchable 102-species table.

## Model & Training Pipeline (`train.py`)

- **Dataset Split:** Combined Oxford `Flowers102` `train` + `val` (`2,040` images) for training; `6,149`-image `test` split held out.
- **Stage 1 (Warmup — 5 epochs):** Froze `model.features` (BatchNorm pinned to `.eval()`) and trained `Dropout(0.3) → Linear(1280 → 102)` with `AdamW(lr=3e-3)`.
- **Stage 2 (Fine-Tuning — 10 epochs):** Unfroze `features[14:]` with differential learning rates (`1e-4` backbone / `6e-4` head), `CosineAnnealingLR`, and `CrossEntropyLoss(label_smoothing=0.1)`.
- **Evaluation:** `89.85%` Test Top-1 | `97.06%` Test Top-5 (`flowers_mobilenetv2.pth`).

## Run Locally

```bash
git clone [https://github.com/kaushikkumar0026-prog/flowers-mobilenetv2.git](https://github.com/kaushikkumar0026-prog/flowers-mobilenetv2.git)
cd flowers-mobilenetv2
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt
streamlit run app.py
```
