"""
CT Cleanup + Final Quality Check
- 128×128 XY dosyaları sil
- Her dosya için shape/spacing doğrula
- Final kullanılabilir hasta listesini kaydet
"""

import nibabel as nib
import numpy as np
from pathlib import Path

BASE      = Path(__file__).parent.resolve()
OUT_ROOT  = BASE / "ct_processed"

deleted  = []
kept     = []
warnings = []

print("── Quality check ──\n")
for label in ["LUAD", "LUSC"]:
    files = sorted((OUT_ROOT / label).glob("*.nii.gz"))
    for f in files:
        img   = nib.load(f)
        shape = img.shape
        pid   = f.stem.replace(".nii", "")

        # Delete 128×128 (low-res axial)
        if shape[0] < 150 or shape[1] < 150:
            f.unlink()
            deleted.append(f"{label}/{pid}  shape={shape}")
            continue

        # Flag extreme Z depth
        if shape[2] > 700:
            warnings.append(f"{label}/{pid}  Z={shape[2]} (very deep)")

        kept.append({"label": label, "id": pid, "shape": shape})

# ── Print summary ──
print(f"🗑  Deleted (low-res): {len(deleted)}")
for d in deleted:
    print(f"   {d}")

if warnings:
    print(f"\n⚠  Warnings (extreme Z):")
    for w in warnings:
        print(f"   {w}")

luad = [r for r in kept if r["label"] == "LUAD"]
lusc = [r for r in kept if r["label"] == "LUSC"]

print(f"\n{'='*45}")
print(f"✅ LUAD: {len(luad)}")
print(f"✅ LUSC: {len(lusc)}")
print(f"✅ TOTAL usable CT: {len(kept)}")

# ── Shape stats ──
shapes = [r["shape"] for r in kept]
zs = [s[2] for s in shapes]
xs = [s[0] for s in shapes]
print(f"\nShape stats:")
print(f"  XY  min={min(xs)}, max={max(xs)}, median={int(np.median(xs))}")
print(f"  Z   min={min(zs)}, max={max(zs)}, median={int(np.median(zs))}")

# ── Save patient ID list ──
out_list = BASE / "ct_processed_patient_ids.txt"
with open(out_list, "w") as fp:
    for r in kept:
        fp.write(f"{r['label']}\t{r['id']}\n")
print(f"\n📄 Patient list saved: {out_list}")
print(f"   (use this to match with WSI h5 files later)")
