from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2

# Canonical Oxford Flowers 102 category names (0-indexed to match torchvision Flowers102 labels)
FLOWERS102_CLASSES = [
    "Pink Primrose", "Hard-Leaved Pocket Orchid", "Canterbury Bells", "Sweet Pea",
    "English Marigold", "Tiger Lily", "Moon Orchid", "Bird of Paradise",
    "Monkshood", "Globe Thistle", "Snapdragon", "Colt's Foot",
    "King Protea", "Spear Thistle", "Yellow Iris", "Globe-Flower",
    "Purple Coneflower", "Peruvian Lily", "Balloon Flower", "Giant White Arum Lily",
    "Fire Lily", "Pincushion Flower", "Fritillary", "Red Ginger",
    "Grape Hyacinth", "Corn Poppy", "Prince of Wales Feathers", "Stemless Gentian",
    "Artichoke", "Sweet William", "Carnation", "Garden Phlox",
    "Love in the Mist", "Mexican Aster", "Alpine Sea Holly", "Ruby-Lipped Cattleya",
    "Cape Flower", "Great Masterwort", "Siam Tulip", "Lenten Rose",
    "Barbeton Daisy", "Daffodil", "Sword Lily", "Poinsettia",
    "Bolero Deep Blue", "Wallflower", "Marigold", "Buttercup",
    "Oxeye Daisy", "Common Dandelion", "Petunia", "Wild Pansy",
    "Primula", "Sunflower", "Pelargonium", "Bishop of Llandaff",
    "Gaura", "Geranium", "Orange Dahlia", "Pink-Yellow Dahlia",
    "Cautleya Spicata", "Japanese Anemone", "Black-Eyed Susan", "Silverbush",
    "Californian Poppy", "Osteospermum", "Spring Crocus", "Bearded Iris",
    "Windflower", "Tree Poppy", "Gazania", "Azalea",
    "Water Lily", "Rose", "Thorn Apple", "Morning Glory",
    "Passion Flower", "Lotus", "Toad Lily", "Anthurium",
    "Frangipani", "Clematis", "Hibiscus", "Columbine",
    "Desert-Rose", "Tree Mallow", "Magnolia", "Cyclamen",
    "Watercress", "Canna Lily", "Hippeastrum", "Bee Balm",
    "Ball Moss", "Foxglove", "Bougainvillea", "Camellia",
    "Mallow", "Mexican Petunia", "Bromelia", "Blanket Flower",
    "Trumpet Creeper", "Blackberry Lily",
]

SAMPLES_DIR = Path("samples")


st.set_page_config(
    page_title="Botanical Species Classifier & Grad-CAM",
    page_icon="🌺",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .status-card {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        background-color: #F8FAFC;
        margin-bottom: 0.75rem;
    }
    .badge-high {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #DCFCE7;
        color: #166534;
    }
    .badge-mid {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #FEF3C7;
        color: #92400E;
    }
    .badge-low {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #FEE2E2;
        color: #991B1B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def build_model(num_classes: int = 102) -> nn.Module:
    model = mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


@st.cache_resource
def load_model(checkpoint_path: str = "flowers_mobilenetv2.pth"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_classes = checkpoint.get("classes", [])
    if (
        len(saved_classes) == len(FLOWERS102_CLASSES)
        and not all(str(c).startswith("Class ") for c in saved_classes)
    ):
        classes = saved_classes
    else:
        classes = FLOWERS102_CLASSES

    mean = tuple(float(x) for x in checkpoint.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in checkpoint.get("std", (0.229, 0.224, 0.225)))
    img_size = int(checkpoint.get("img_size", 224))
    top1_acc = float(checkpoint.get("top1_acc", 0.0))
    top5_acc = float(checkpoint.get("top5_acc", 0.0))

    model = build_model(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, classes, mean, std, img_size, top1_acc, top5_acc


def to_rgb_safe(pil_img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(pil_img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def preprocess_flower(
    pil_img: Image.Image,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    crop_size: int = 224,
    resize_short: int = 256,
):
    rgb = to_rgb_safe(pil_img)
    w, h = rgb.size
    if w <= h:
        new_w = resize_short
        new_h = max(resize_short, int(round(h * resize_short / max(1, w))))
    else:
        new_h = resize_short
        new_w = max(resize_short, int(round(w * resize_short / max(1, h))))

    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = (new_w - crop_size) // 2
    top = (new_h - crop_size) // 2
    crop_img = resized.crop((left, top, left + crop_size, top + crop_size))

    arr = np.asarray(crop_img, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    norm = (arr - mean_arr) / std_arr
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)
    return rgb, crop_img, tensor


def compute_probabilities(model: nn.Module, tensor_in: torch.Tensor, use_tta: bool):
    with torch.no_grad():
        logits_orig = model(tensor_in)
        probs_orig = F.softmax(logits_orig, dim=1).squeeze(0)
        if use_tta:
            flipped = torch.flip(tensor_in, dims=[3])
            logits_flip = model(flipped)
            probs_flip = F.softmax(logits_flip, dim=1).squeeze(0)
            probs = 0.5 * (probs_orig + probs_flip)
        else:
            probs = probs_orig
    return probs, probs_orig


def compute_gradcam(model: nn.Module, tensor_in: torch.Tensor, target_idx: int) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        feat_base = model.features(tensor_in)
    feat_var = feat_base.detach().clone().requires_grad_(True)
    pooled = F.adaptive_avg_pool2d(feat_var, (1, 1))
    flat = torch.flatten(pooled, 1)
    logits = model.classifier(flat)
    score = logits[0, target_idx]
    model.zero_grad(set_to_none=True)
    score.backward()

    grads = feat_var.grad
    if grads is None:
        return np.zeros((7, 7), dtype=np.float32)

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feat_var.detach()).sum(dim=1)).squeeze(0)
    cam_np = cam.cpu().numpy()
    cmin, cmax = float(cam_np.min()), float(cam_np.max())
    if cmax > cmin:
        return (cam_np - cmin) / (cmax - cmin)
    return np.zeros_like(cam_np, dtype=np.float32)


def apply_thermal_colormap(norm_map: np.ndarray) -> np.ndarray:
    v = np.clip(norm_map, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    r = np.interp(v, stops, [15, 30, 250, 255, 220])
    g = np.interp(v, stops, [23, 144, 215, 120, 38])
    b = np.interp(v, stops, [42, 255, 50, 20, 38])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def make_gradcam_images(crop_img: Image.Image, cam_map: np.ndarray, overlay_alpha: float = 0.55):
    size = crop_img.size[0]
    cam_pil = Image.fromarray((np.clip(cam_map, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    cam_up = np.asarray(cam_pil.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    heat_rgb = apply_thermal_colormap(cam_up)
    raw_heat_img = Image.fromarray(heat_rgb, mode="RGB")

    base_rgb = np.asarray(crop_img, dtype=np.float32)
    alpha = np.clip(0.14 + overlay_alpha * cam_up[..., None], 0.0, 0.78)
    blended = np.clip((1.0 - alpha) * base_rgb + alpha * heat_rgb.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    overlay_img = Image.fromarray(blended, mode="RGB")
    return raw_heat_img, overlay_img


def list_sample_images() -> list[Path]:
    if not SAMPLES_DIR.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted([p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in exts])


def pretty_sample_name(path: Path) -> str:
    return path.stem.replace("_", " ").replace("-", " ").title()


def frame_original_preview(rgb_img: Image.Image, size: int = 224) -> Image.Image:
    w, h = rgb_img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (248, 250, 252))
    canvas.paste(rgb_img, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.Resampling.BILINEAR)


def append_history(source: str, prediction: str, confidence: float, margin: float, top2: str, tta_used: bool, status: str, actual: str = ""):
    st.session_state.history_counter += 1
    st.session_state.eval_history.insert(
        0,
        {
            "ID": st.session_state.history_counter,
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Source": source,
            "Prediction": prediction,
            "Confidence (%)": round(float(confidence), 1),
            "Margin (%)": round(float(margin), 1),
            "Top-2": top2,
            "Flip TTA": "Yes" if tta_used else "No",
            "Status": status,
            "Actual Label": actual,
        },
    )


if "eval_history" not in st.session_state:
    st.session_state.eval_history = []
if "history_counter" not in st.session_state:
    st.session_state.history_counter = 0

model, classes, mean, std, img_size, top1_acc, top5_acc = load_model()
sample_paths = list_sample_images()

with st.sidebar:
    st.header("Inference Controls")
    input_options = ["Upload Photo", "Camera Snapshot"]
    if sample_paths:
        input_options.insert(0, "Demo Gallery")
    input_mode = st.radio("Choose Input Source", input_options)

    use_tta = st.toggle(
        "Horizontal-Flip TTA",
        value=True,
        help="Averages predictions across the image and its horizontal mirror to smooth viewpoint noise.",
    )
    overlay_strength = st.slider(
        "Grad-CAM Overlay Strength",
        min_value=0.25,
        max_value=0.75,
        value=0.55,
        step=0.05,
    )

    st.divider()
    st.markdown("**Model Specs**")
    st.caption(
        f"• **Backbone:** `MobileNetV2` (`IMAGENET1K_V2`)\n"
        f"• **Classes:** {len(classes)} Oxford flower species\n"
        f"• **Input:** `{img_size} × {img_size}` RGB\n"
        f"• **Test Top-1:** `{top1_acc:.2f}%`\n"
        f"• **Test Top-5:** `{top5_acc:.2f}%`\n"
        "• **Grad-CAM Layer:** `features` (`1280 × 7 × 7`)"
    )

st.title("🌺 Botanical Species Classifier & Grad-CAM")
st.markdown(
    "Fine-tuned **`MobileNetV2` transfer learning** across **102 real-world flower species** "
    "with **RGB Grad-CAM explainability**, optional horizontal-flip **TTA**, and live session evaluation."
)

tab_infer, tab_history, tab_guide = st.tabs(
    [
        "🔬 Classify & Explain",
        f"📋 Session History ({len(st.session_state.eval_history)})",
        "🌸 Model & 102 Species",
    ]
)

with tab_infer:
    col_in, col_out = st.columns([0.92, 1.28], gap="large")
    raw_pil = None
    source_label = input_mode

    with col_in:
        st.subheader("1. Flower Photo Input")
        if input_mode == "Demo Gallery":
            selected_sample = st.selectbox(
                "Pick a sample photo",
                sample_paths,
                format_func=pretty_sample_name,
            )
            raw_pil = Image.open(selected_sample)
            source_label = f"Gallery: {pretty_sample_name(selected_sample)}"
            st.image(to_rgb_safe(raw_pil), caption=pretty_sample_name(selected_sample), width="stretch")

        elif input_mode == "Upload Photo":
            uploaded = st.file_uploader(
                "Upload a flower image (PNG, JPG, WebP)",
                type=["png", "jpg", "jpeg", "webp"],
            )
            if uploaded is not None:
                raw_pil = Image.open(uploaded)
                source_label = f"Upload: {uploaded.name}"
                st.image(to_rgb_safe(raw_pil), caption="Uploaded Photo (EXIF corrected)", width="stretch")
            elif not sample_paths:
                st.caption("Tip: add 5–6 sample JPEGs inside a `samples/` folder to enable a one-click Demo Gallery.")

        else:
            cam_photo = st.camera_input("Capture a flower photo")
            if cam_photo is not None:
                raw_pil = Image.open(cam_photo)
                source_label = "Camera Snapshot"

    with col_out:
        st.subheader("2. Prediction & Visual Explainability")
        if raw_pil is None:
            st.info("Upload a flower photo, snap one with your camera, or pick from the Demo Gallery to run inference and Grad-CAM.")
        else:
            orig_rgb, crop_224, tensor_in = preprocess_flower(
                raw_pil, mean=mean, std=std, crop_size=img_size, resize_short=256
            )
            probs, probs_single = compute_probabilities(model, tensor_in, use_tta=use_tta)
            top5_probs, top5_idx = torch.topk(probs, k=5)

            top1_idx = int(top5_idx[0].item())
            top1_name = classes[top1_idx]
            top1_conf = float(top5_probs[0].item() * 100.0)
            top2_name = classes[int(top5_idx[1].item())]
            top2_conf = float(top5_probs[1].item() * 100.0)
            margin = top1_conf - top2_conf
            single_conf = float(probs_single[top1_idx].item() * 100.0)

            m1, m2, m3 = st.columns(3)
            m1.metric("Top Prediction", top1_name)
            delta_str = f"{top1_conf - single_conf:+.1f}% vs no-TTA" if use_tta else None
            m2.metric("Confidence", f"{top1_conf:.1f}%", delta=delta_str)
            m3.metric("Top-1 vs Top-2 Margin", f"{margin:.1f}%")

            if margin >= 35.0 and top1_conf >= 65.0:
                badge_html = '<span class="badge-high">High Certainty</span>'
                verdict = f"Strong separation over runner-up <strong>{top2_name}</strong> ({top2_conf:.1f}%)."
            elif margin >= 12.0:
                badge_html = '<span class="badge-mid">Moderate Certainty</span>'
                verdict = f"Leading <strong>{top2_name}</strong> ({top2_conf:.1f}%), with some visual overlap."
            else:
                badge_html = '<span class="badge-low">Ambiguous Prediction</span>'
                verdict = (
                    f"Close call between <strong>{top1_name}</strong> ({top1_conf:.1f}%) and "
                    f"<strong>{top2_name}</strong> ({top2_conf:.1f}%)."
                )
            st.markdown(
                f'<div class="status-card">{badge_html}&nbsp;&nbsp;{verdict}</div>',
                unsafe_allow_html=True,
            )

            top5_df = pd.DataFrame(
                {
                    "Rank": [f"#{k + 1}" for k in range(5)],
                    "Species": [classes[int(top5_idx[k].item())] for k in range(5)],
                    "Class ID": [int(top5_idx[k].item()) for k in range(5)],
                    "Probability": [float(top5_probs[k].item() * 100.0) for k in range(5)],
                }
            )
            st.dataframe(
                top5_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Probability": st.column_config.ProgressColumn(
                        "Confidence (%)",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=100.0,
                    ),
                },
            )

            st.caption("Log this prediction to track real-world performance in **Session History**:")
            b1, b2, b3 = st.columns([1.05, 1.15, 1.05])
            if b1.button("✅ Mark Correct", key="flw_ok", width="stretch"):
                append_history(source_label, top1_name, top1_conf, margin, top2_name, use_tta, "Correct", top1_name)
                st.toast(f"Logged '{top1_name}' as Correct")
            with b2.popover("❌ Flag Error", width="stretch"):
                actual_val = st.text_input("Actual species (optional)", key="flw_actual_in", placeholder="e.g., Sunflower")
                if st.button("Save Misclassification", key="flw_save_err", type="primary", width="stretch"):
                    append_history(source_label, top1_name, top1_conf, margin, top2_name, use_tta, "Incorrect", actual_val.strip())
                    st.toast(f"Logged '{top1_name}' as Incorrect")
            if b3.button("💾 Log Unreviewed", key="flw_unrev", width="stretch"):
                append_history(source_label, top1_name, top1_conf, margin, top2_name, use_tta, "Unreviewed", "")
                st.toast(f"Saved '{top1_name}' to Session History")

            st.divider()
            st.markdown("**🔥 Pipeline X-Ray & RGB Grad-CAM**")
            target_options = [
                f"#{k + 1} {classes[int(top5_idx[k].item())]} ({float(top5_probs[k].item() * 100.0):.1f}%)"
                for k in range(5)
            ]
            sel_c, info_c = st.columns([1.25, 1.75])
            chosen_label = sel_c.selectbox(
                "Inspect Grad-CAM focus for species:",
                options=target_options,
                index=0,
            )
            sel_rank = target_options.index(chosen_label)
            sel_class_idx = int(top5_idx[sel_rank].item())
            sel_name = classes[sel_class_idx]
            info_c.caption(
                f"Saliency computed via final `MobileNetV2` feature volume (`1280 × 7 × 7`) for **{sel_name}**. "
                "Warm red/yellow zones mark the petals or structures driving that class logit."
            )

            cam_7 = compute_gradcam(model, tensor_in, sel_class_idx)
            raw_heat_img, overlay_img = make_gradcam_images(crop_224, cam_7, overlay_alpha=overlay_strength)

            p1, p2, p3, p4 = st.columns(4)
            p1.image(frame_original_preview(orig_rgb, 224), caption=f"1. Original ({orig_rgb.size[0]}×{orig_rgb.size[1]})", width="stretch")
            p2.image(crop_224, caption=f"2. Center Crop ({img_size}×{img_size})", width="stretch")
            p3.image(raw_heat_img, caption="3. Raw Grad-CAM (7×7 upscaled)", width="stretch")
            p4.image(overlay_img, caption=f"4. Overlay ({sel_name})", width="stretch")

            if use_tta:
                st.caption(
                    f"TTA note: Confidence shows the average of the original photo and its horizontal mirror; "
                    f"Grad-CAM visualizes the unflipped view (original score for **{top1_name}**: `{single_conf:.1f}%`)."
                )

with tab_history:
    st.subheader("Live Human-in-the-Loop Evaluation Log")
    history = st.session_state.eval_history
    if not history:
        st.info("No flower predictions logged yet. Classify an image and click **Mark Correct**, **Flag Error**, or **Log Unreviewed**.")
    else:
        df_hist = pd.DataFrame(history)
        reviewed = df_hist[df_hist["Status"].isin(["Correct", "Incorrect"])]
        n_total = len(df_hist)
        n_rev = len(reviewed)
        n_ok = int((reviewed["Status"] == "Correct").sum())
        acc = (100.0 * n_ok / n_rev) if n_rev > 0 else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Logged", n_total)
        k2.metric("Reviewed", n_rev)
        k3.metric("Live Accuracy", f"{acc:.1f}%" if n_rev > 0 else "—")
        k4.metric("Avg Confidence", f"{df_hist['Confidence (%)'].mean():.1f}%")

        f_col, d_col, c_col = st.columns([1.4, 1.0, 0.8])
        status_filter = f_col.selectbox("Filter by status", ["All", "Correct", "Incorrect", "Unreviewed"])
        d_col.download_button(
            "⬇️ Export CSV",
            data=df_hist.to_csv(index=False).encode("utf-8"),
            file_name="flowers_session_eval.csv",
            mime="text/csv",
            width="stretch",
        )
        if c_col.button("🗑️ Clear Log", width="stretch"):
            st.session_state.eval_history = []
            st.rerun()

        filtered = df_hist if status_filter == "All" else df_hist[df_hist["Status"] == status_filter]
        edited = st.data_editor(
            filtered,
            key="flower_hist_editor",
            width="stretch",
            hide_index=True,
            disabled=["ID", "Time", "Source", "Prediction", "Confidence (%)", "Margin (%)", "Top-2", "Flip TTA"],
            column_config={
                "Status": st.column_config.SelectboxColumn(
                    "Status", options=["Unreviewed", "Correct", "Incorrect"], required=True
                ),
                "Actual Label": st.column_config.TextColumn("Actual Label"),
            },
        )
        if st.button("Save Table Edits"):
            updates = {int(r["ID"]): (r["Status"], str(r["Actual Label"] or "")) for _, r in edited.iterrows()}
            for item in st.session_state.eval_history:
                if item["ID"] in updates:
                    item["Status"], item["Actual Label"] = updates[item["ID"]]
            st.toast("Evaluation log updated")
            st.rerun()

with tab_guide:
    st.subheader("Transfer Learning Setup & Results")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Two-Stage Training Recipe (`train.py`)**")
        recipe_df = pd.DataFrame(
            [
                {"Stage": "Stage 1: Warmup", "Trainable Layers": "Classifier Head Only (frozen backbone)", "Epochs": 5, "LR": "3e-3"},
                {"Stage": "Stage 2: Fine-Tune", "Trainable Layers": "features[14:] + Classifier Head", "Epochs": 10, "LR": "1e-4 / 6e-4"},
            ]
        )
        st.dataframe(recipe_df, width="stretch", hide_index=True)
        st.caption(
            "BatchNorm layers inside frozen blocks were pinned to `.eval()` mode so pretrained "
            "ImageNet statistics stay intact on the 2,040-image train+val split."
        )
    with g2:
        st.markdown("**Evaluation Metrics (6,149 Untouched Test Images)**")
        e1, e2 = st.columns(2)
        e1.metric("Test Top-1 Accuracy", f"{top1_acc:.2f}%")
        e2.metric("Test Top-5 Accuracy", f"{top5_acc:.2f}%")
        st.caption(
            "Trained with `AdamW`, `CosineAnnealingLR`, and `CrossEntropyLoss(label_smoothing=0.1)` "
            "using `RandomResizedCrop`, horizontal flips, rotation, and color jitter."
        )

    st.divider()
    st.markdown("**Supported Flower Species (102 Classes)**")
    search = st.text_input("Search species name", placeholder="e.g., Lily, Orchid, Rose, Dahlia")
    species_df = pd.DataFrame(
        [{"Class ID": idx, "Species Name": name} for idx, name in enumerate(classes)]
    )
    if search.strip():
        species_df = species_df[species_df["Species Name"].str.contains(search.strip(), case=False, na=False)]
    st.dataframe(species_df, width="stretch", hide_index=True, height=340)