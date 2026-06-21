"""
DICOM → NIfTI Conversion Pipeline
CT: 67 LUAD + 37 LUSC patients
Input:  ct_data/LUAD/tcga_luad/
        ct_data/LUSC/tcga_lusc/
Output: ct_nifti/LUAD/<patient_id>.nii.gz
        ct_nifti/LUSC/<patient_id>.nii.gz

Requirements:
    pip install dcm2niix   # or conda install -c conda-forge dcm2niix
    pip install pydicom nibabel tqdm
"""

import os
import subprocess
import shutil
from pathlib import Path
from tqdm import tqdm
import nibabel as nib
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────
BASE     = Path(__file__).parent.resolve()
CT_ROOT  = BASE / "ct_data"
OUT_ROOT = BASE / "ct_nifti"

SUBSETS = {
    "LUAD": CT_ROOT / "LUAD" / "tcga_luad",
    "LUSC": CT_ROOT / "LUSC" / "tcga_lusc",
}

# ── Helpers ────────────────────────────────────────────────────────────────
def find_dicom_series_dirs(patient_dir: Path):
    """
    TCIA structure:  patient_dir / <date> / <series_uid> / *.dcm
    Returns list of leaf dirs that actually contain .dcm files.
    """
    dcm_dirs = []
    for root, _, files in os.walk(patient_dir):
        if any(f.lower().endswith(".dcm") for f in files):
            dcm_dirs.append(Path(root))
    return dcm_dirs


def pick_best_series(dcm_dirs: list[Path]) -> Path:
    """
    When a patient has multiple series, pick the one with the most slices
    (usually the full chest CT, not a scout or localizer).
    """
    return max(dcm_dirs, key=lambda d: len(list(d.glob("*.dcm"))))


def convert_patient(patient_dir: Path, out_dir: Path, patient_id: str) -> bool:
    """
    Run dcm2niix on best series dir → rename output to <patient_id>.nii.gz
    Returns True on success.
    """
    series_dir = pick_best_series(find_dicom_series_dirs(patient_dir))
    tmp_dir = out_dir / f"_tmp_{patient_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "dcm2niix",
        "-z", "y",          # gzip output
        "-f", patient_id,   # filename = patient_id
        "-o", str(tmp_dir),
        str(series_dir),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    # find the produced .nii.gz (dcm2niix may append suffixes)
    nii_files = list(tmp_dir.glob("*.nii.gz"))
    if not nii_files:
        print(f"  [FAIL] {patient_id}: dcm2niix produced no output")
        print(result.stderr[-500:] if result.stderr else "")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False

    # keep the largest file if multiple (e.g. multi-echo artifacts)
    best = max(nii_files, key=lambda f: f.stat().st_size)
    dest = out_dir / f"{patient_id}.nii.gz"
    shutil.move(str(best), str(dest))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return True


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    failed = []

    for label, src_root in SUBSETS.items():
        out_dir = OUT_ROOT / label
        out_dir.mkdir(parents=True, exist_ok=True)

        patient_dirs = sorted([d for d in src_root.iterdir() if d.is_dir()])
        print(f"\n{'='*55}")
        print(f"  {label}: {len(patient_dirs)} patients  →  {out_dir}")
        print(f"{'='*55}")

        for p_dir in tqdm(patient_dirs, desc=label):
            patient_id = p_dir.name          # e.g. TCGA-05-4244
            out_file   = out_dir / f"{patient_id}.nii.gz"

            if out_file.exists():
                tqdm.write(f"  [SKIP] {patient_id} — already converted")
                continue

            ok = convert_patient(p_dir, out_dir, patient_id)
            if not ok:
                failed.append(f"{label}/{patient_id}")

    # ── Summary ──
    print("\n" + "="*55)
    all_nii = list(OUT_ROOT.rglob("*.nii.gz"))
    print(f"✅ Total NIfTI files: {len(all_nii)}")
    if failed:
        print(f"❌ Failed ({len(failed)}):")
        for f in failed:
            print(f"   {f}")
    else:
        print("All conversions successful.")

    # ── Quick sanity check on first file ──
    if all_nii:
        sample = all_nii[0]
        img = nib.load(sample)
        print(f"\nSample: {sample.name}")
        print(f"  Shape  : {img.shape}")
        print(f"  Spacing: {img.header.get_zooms()}")
        print(f"  Dtype  : {img.get_data_dtype()}")


if __name__ == "__main__":
    main()