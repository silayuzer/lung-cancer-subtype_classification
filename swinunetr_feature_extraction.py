"""
SwinUNETR CT Feature Extraction
- Input  : ct_processed/{LUAD,LUSC}/*.nii.gz
- Output : features_ct/{LUAD,LUSC}/<patient_id>.h5
           Each h5: dataset "features" shape (768,) — global avg pooled

Only processes patients in paired_patients.tsv (27 paired).

pip install monai[all] torch torchvision h5py nibabel tqdm
"""

import torch
import numpy as np
import nibabel as nib
import h5py
from pathlib import Path
from tqdm import tqdm

# monai SwinUNETR
from monai.networks.nets import SwinUNETR

# ── Config ─────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent.resolve()
CT_ROOT    = BASE / "ct_processed"
OUT_ROOT   = BASE / "features_ct"
PAIRED_TSV = BASE / "paired_patients.tsv"

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_SHAPE = (96, 96, 96)   # SwinUNETR standard input crop

# ── Load paired patient list ───────────────────────────────────────────────
paired = []
with open(PAIRED_TSV) as f:
    next(f)  # skip header
    for line in f:
        pid, label, ct_file, wsi_h5 = line.strip().split("\t")
        paired.append({"pid": pid, "label": label, "ct_file": BASE / ct_file})

print(f"Paired patients: {len(paired)}")
print(f"Device: {DEVICE}\n")

# ── Build SwinUNETR encoder ────────────────────────────────────────────────
# Use SwinUNETR as encoder only — we take the encoder output before decoder
model = SwinUNETR(
    spatial_dims   = 3,
    in_channels    = 1,
    out_channels   = 14,       # segmentation head (unused), just need encoder
    feature_size   = 48,       # base feature size → bottleneck = 768
    use_checkpoint = True,     # gradient checkpointing for memory
)

# Load pretrained weights from MONAI model zoo (SSL pretrained on CT)
# Downloads ~400MB on first run
print("Loading pretrained SwinUNETR weights...")
WEIGHTS_PT = BASE / "pretrained_weights" / "swin_unetr_btcv_segmentation" / "models" / "model.pt"
try:
    weights = torch.load(WEIGHTS_PT, map_location="cpu", weights_only=False)
    # weights keys: "swinViT.*" + decoder keys — load full model
    missing, unexpected = model.load_state_dict(weights, strict=False)
    swin_missing = [k for k in missing if "swinViT" in k]
    print(f"✅ Pretrained weights loaded")
    print(f"   swinViT missing keys : {len(swin_missing)} (should be 0)")
    print(f"   Total missing        : {len(missing)}")
except Exception as e:
    print(f"⚠ Could not load pretrained weights: {e}")
    print("  Continuing with random init")

model = model.to(DEVICE)
model.eval()

# ── Preprocessing ──────────────────────────────────────────────────────────
def center_crop_or_pad(vol: np.ndarray, target=(96, 96, 96)) -> np.ndarray:
    """Crop or pad volume to target shape."""
    result = np.zeros(target, dtype=vol.dtype)
    for i, (sv, st) in enumerate(zip(vol.shape, target)):
        pass  # compute slices below
    
    slices_in  = []
    slices_out = []
    for sv, st in zip(vol.shape, target):
        if sv >= st:
            start = (sv - st) // 2
            slices_in.append(slice(start, start + st))
            slices_out.append(slice(0, st))
        else:
            pad = (st - sv) // 2
            slices_in.append(slice(0, sv))
            slices_out.append(slice(pad, pad + sv))
    
    result[slices_out[0], slices_out[1], slices_out[2]] = \
        vol[slices_in[0],  slices_in[1],  slices_in[2]]
    return result


def load_ct(nii_path: Path) -> torch.Tensor:
    """Load NIfTI → center crop 96³ → torch tensor (1,1,D,H,W)."""
    vol = nib.load(nii_path).get_fdata(dtype=np.float32)
    # Already normalized [0,1] from ct_resample.py
    vol = center_crop_or_pad(vol, TARGET_SHAPE)
    tensor = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)  # (1,1,H,W,D)
    return tensor.to(DEVICE)


# ── Feature extraction ─────────────────────────────────────────────────────
@torch.no_grad()
def extract_features(nii_path: Path) -> np.ndarray:
    """Run SwinUNETR encoder → global avg pool → (768,) vector."""
    x = load_ct(nii_path)
    # SwinUNETR swinViT returns list of hidden states at different scales
    # hidden_states[-1] is the bottleneck: (B, 768, D/32, H/32, W/32)
    hidden_states = model.swinViT(x, normalize=True)
    bottleneck = hidden_states[-1]           # (1, 768, 3, 3, 3)
    feat = bottleneck.mean(dim=[2, 3, 4])   # global avg pool → (1, 768)
    return feat.squeeze(0).cpu().numpy()     # (768,)


# ── Main loop ──────────────────────────────────────────────────────────────
failed = []

for rec in tqdm(paired, desc="SwinUNETR"):
    out_path = OUT_ROOT / rec["label"] / f"{rec['pid']}.h5"
    if out_path.exists():
        tqdm.write(f"  [SKIP] {rec['pid']}")
        continue

    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        feat = extract_features(rec["ct_file"])   # (768,)
        with h5py.File(out_path, "w") as hf:
            hf.create_dataset("features", data=feat)
            hf.attrs["patient_id"] = rec["pid"]
            hf.attrs["label"]      = rec["label"]
            hf.attrs["feat_dim"]   = 768
        tqdm.write(f"  ✓ {rec['pid']}  feat={feat.shape}  "
                   f"norm={np.linalg.norm(feat):.2f}")
    except Exception as e:
        tqdm.write(f"  ✗ {rec['pid']}: {e}")
        failed.append(rec["pid"])

# ── Summary ────────────────────────────────────────────────────────────────
all_h5 = list(OUT_ROOT.rglob("*.h5"))
print(f"\n{'='*45}")
print(f"✅ CT features extracted: {len(all_h5)}")
if failed:
    print(f"❌ Failed: {failed}")

# Verify one file
if all_h5:
    with h5py.File(all_h5[0], "r") as hf:
        f = hf["features"][:]
        print(f"\nSample: {all_h5[0].name}")
        print(f"  Shape : {f.shape}")
        print(f"  Norm  : {np.linalg.norm(f):.4f}")
        print(f"  Range : [{f.min():.4f}, {f.max():.4f}]")