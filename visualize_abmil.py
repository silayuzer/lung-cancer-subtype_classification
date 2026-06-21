import os
import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
from scipy.ndimage import gaussian_filter

from cross_modal_fusion import CrossModalFusion
from dataset import load_paired_patients, LABEL_FOLDER

_BASE = Path(__file__).parent.resolve()
PROJECT_DIR = str(_BASE)
WSI_FEAT_DIR = str(_BASE / "features_uni2")
CT_FEAT_DIR = str(_BASE / "features_ct")
PAIRED_TSV = str(_BASE / "paired_patients.tsv")
OUTPUT_DIR = str(_BASE / "fusion_results" / "abmil_heatmaps")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATCH_SIZE = 256


def filter_outlier_coords(coords, attn, iqr_factor=1.5):
    for axis in [0, 1]:
        q1, q3 = np.percentile(coords[:, axis], 25), np.percentile(coords[:, axis], 75)
        iqr = q3 - q1
        mask = (coords[:, axis] >= q1 - iqr_factor * iqr) & (coords[:, axis] <= q3 + iqr_factor * iqr)
        coords, attn = coords[mask], attn[mask]
    return coords, attn


def get_attention_weights(model, wsi_patches, ct_feat):
    model.eval()
    with torch.no_grad():
        wsi_patches = wsi_patches.to(DEVICE)
        ct_feat = ct_feat.unsqueeze(0).to(DEVICE)
        _, _, _, attn_weights = model(wsi_patches, ct_feat, return_attn=True)
    return attn_weights.cpu().numpy()


def coords_to_canvas(coords, attn, patch_size=PATCH_SIZE, sigma=2):
    x_min = (coords[:, 0].min() // patch_size) * patch_size
    y_min = (coords[:, 1].min() // patch_size) * patch_size

    cols = ((coords[:, 0] - x_min) // patch_size).astype(int)
    rows = ((coords[:, 1] - y_min) // patch_size).astype(int)

    W = cols.max() + 1
    H = rows.max() + 1

    canvas = np.zeros((H, W), dtype=np.float32)
    tissue_mask = np.zeros((H, W), dtype=bool)

    for i in range(len(coords)):
        r, c = rows[i], cols[i]
        if canvas[r, c] < attn[i]:
            canvas[r, c] = attn[i]
        tissue_mask[r, c] = True

    canvas_smooth = gaussian_filter(canvas, sigma=sigma)
    canvas_masked = np.where(tissue_mask, canvas_smooth, np.nan)
    return canvas_masked, tissue_mask, rows, cols


def visualize_patient(model, pid, label, wsi_h5_name):
    label_name = "LUAD" if label == 0 else "LUSC"

    if not wsi_h5_name.endswith(".h5"):
        wsi_h5_name = wsi_h5_name + ".h5"
    wsi_path = os.path.join(WSI_FEAT_DIR, wsi_h5_name)
    with h5py.File(wsi_path, "r") as f:
        patches = torch.tensor(f["features"][:], dtype=torch.float32)
        coords = f["coords"][:].astype(np.int64)

    subfolder = LABEL_FOLDER[label]
    ct_path = os.path.join(CT_FEAT_DIR, subfolder, f"{pid}.h5")
    with h5py.File(ct_path, "r") as f:
        ct_feat = torch.tensor(f["features"][:], dtype=torch.float32)
    if ct_feat.dim() > 1:
        ct_feat = ct_feat.mean(0)

    attn = get_attention_weights(model, patches, ct_feat)
    coords, attn = filter_outlier_coords(coords, attn)

    canvas, tissue_mask, rows, cols = coords_to_canvas(coords, attn)

    top_k = 50
    top_idx = np.argsort(attn)[-top_k:]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor("white")

    cmap_hot = plt.cm.hot.copy()
    cmap_hot.set_bad(color="black")
    im = axes[0].imshow(canvas, cmap=cmap_hot, interpolation="bilinear", vmin=0)
    axes[0].set_title(f"ABMIL Attention Heatmap\n{pid} ({label_name})", fontsize=13, fontweight="bold", pad=10)
    axes[0].axis("off")
    cbar = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("Attention Score", fontsize=11)
    cbar.formatter.set_powerlimits((-3, 3))
    cbar.update_ticks()

    H, W = canvas.shape
    axes[1].set_facecolor("#E8EEF4")
    tissue_display = tissue_mask.astype(float)
    axes[1].imshow(tissue_display, cmap="Blues", alpha=0.35, interpolation="nearest", vmin=0, vmax=1)

    max_attn_top = attn[top_idx].max() + 1e-8
    for i in top_idx:
        r, c = rows[i], cols[i]
        norm_score = attn[i] / max_attn_top
        color = plt.cm.YlOrRd(0.3 + 0.7 * norm_score)
        rect = Rectangle((c - 0.5, r - 0.5), 1, 1, linewidth=0.3,
                          edgecolor="white", facecolor=color, alpha=0.92)
        axes[1].add_patch(rect)

    axes[1].set_xlim(-0.5, W - 0.5)
    axes[1].set_ylim(H - 0.5, -0.5)
    axes[1].set_title(f"Top-{top_k} Attention Patches\n{pid} ({label_name})", fontsize=13, fontweight="bold", pad=10)
    axes[1].axis("off")

    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar2 = plt.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar2.set_label("Relative Attention", fontsize=11)

    plt.suptitle("Cross-Modal Transformer — WSI Attention Visualization", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"{pid}_abmil_heatmap.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {out_path}")


def run_visualization(n_patients=6):
    patient_ids, labels, wsi_h5s = load_paired_patients(PAIRED_TSV)

    model = CrossModalFusion(
        wsi_dim=1536, ct_dim=768, fusion_dim=512, abmil_hidden=256,
        num_heads=8, num_fusion_layers=2, num_classes=2, dropout=0.15, abmil_dropout=0.25,
    ).to(DEVICE)

    weights_path = os.path.join(PROJECT_DIR, "fusion_results", "best_model.pth")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        print(f"Loaded weights from {weights_path}")
    else:
        print("WARNING: No saved weights found, using random init")

    luad_done, lusc_done = 0, 0
    for pid, label, wsi_h5 in zip(patient_ids, labels, wsi_h5s):
        if label == 0 and luad_done < n_patients // 2:
            visualize_patient(model, pid, label, wsi_h5)
            luad_done += 1
        elif label == 1 and lusc_done < n_patients // 2:
            visualize_patient(model, pid, label, wsi_h5)
            lusc_done += 1
        if luad_done + lusc_done >= n_patients:
            break

    print(f"\nAll heatmaps saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    run_visualization(n_patients=6)