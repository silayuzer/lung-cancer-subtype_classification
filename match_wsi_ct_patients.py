"""
WSI ↔ CT Patient Matching
WSI : features_uni2/*.h5   (patient_id from filename)
CT  : ct_processed_patient_ids.txt

TCGA ID format: TCGA-XX-XXXX  (first 3 parts, ignore sample/vial suffix)
"""

from pathlib import Path

BASE        = Path(__file__).parent.resolve()
WSI_FEAT    = BASE / "features_uni2"
CT_LIST     = BASE / "ct_processed_patient_ids.txt"
OUT_MATCHED = BASE / "paired_patients.tsv"

# ── Load CT patients ───────────────────────────────────
ct_patients = {}   # id → label
with open(CT_LIST) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        label, pid = line.split("\t")
        # normalize to TCGA-XX-XXXX (3-part)
        short = "-".join(pid.split("-")[:3])
        ct_patients[short] = {"label": label, "ct_id": pid}

print(f"CT patients  : {len(ct_patients)}")

# ── Load WSI patients ──────────────────────────────────
wsi_patients = {}  # short_id → h5 path
for h5 in sorted(WSI_FEAT.glob("*.h5")):
    pid   = h5.stem                           # e.g. TCGA-05-4244 or longer
    short = "-".join(pid.split("-")[:3])
    wsi_patients[short] = h5

print(f"WSI patients : {len(wsi_patients)}")

# ── Find overlap ───────────────────────────────────────
paired = []
for short, ct_info in ct_patients.items():
    if short in wsi_patients:
        paired.append({
            "patient_id" : short,
            "label"      : ct_info["label"],
            "ct_id"      : ct_info["ct_id"],
            "wsi_h5"     : wsi_patients[short].name,
        })

paired.sort(key=lambda x: (x["label"], x["patient_id"]))

# ── Print ──────────────────────────────────────────────
luad_p = [p for p in paired if p["label"] == "LUAD"]
lusc_p = [p for p in paired if p["label"] == "LUSC"]

print(f"\n{'='*50}")
print(f"✅ PAIRED patients (CT + WSI both exist):")
print(f"   LUAD : {len(luad_p)}")
print(f"   LUSC : {len(lusc_p)}")
print(f"   TOTAL: {len(paired)}")

print(f"\nPaired list:")
for p in paired:
    print(f"  {p['label']}  {p['patient_id']}  ct={p['ct_id']}  wsi={p['wsi_h5']}")

# ── CT-only (no WSI) ───────────────────────────────────
ct_only = [pid for pid in ct_patients if pid not in {p["patient_id"] for p in paired}]
print(f"\nCT-only (no WSI): {len(ct_only)}")

# ── WSI-only (no CT) ───────────────────────────────────
wsi_only = [pid for pid in wsi_patients if pid not in {p["patient_id"] for p in paired}]
print(f"WSI-only (no CT): {len(wsi_only)}")

# ── Save TSV ───────────────────────────────────────────
with open(OUT_MATCHED, "w") as f:
    f.write("patient_id\tlabel\tct_file\twsi_h5\n")
    for p in paired:
        ct_file = f"ct_processed/{p['label']}/{p['ct_id']}.nii.gz"
        f.write(f"{p['patient_id']}\t{p['label']}\t{ct_file}\t{p['wsi_h5']}\n")

print(f"\n📄 Saved: {OUT_MATCHED}")
