import openslide
import os
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm
import cv2
import time

PATCH_SIZE = 256
PATCH_LEVEL = 0
TISSUE_THRESHOLD = 0.6
STRIDE = 256

_BASE = Path(__file__).parent.resolve()
WSI_DIR = str(_BASE / "wsi_data")
OUTPUT_DIR = str(_BASE / "patches")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_tissue_mask(slide):
    thumb = slide.get_thumbnail((1024, 1024))
    thumb_np = np.array(thumb.convert("RGB"))
    gray = cv2.cvtColor(thumb_np, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask, thumb_np.shape[:2]

def extract_coords(slide_path):
    slide_name = os.path.basename(slide_path).replace(".svs", "")
    output_path = os.path.join(OUTPUT_DIR, slide_name + ".h5")

    if os.path.exists(output_path):
        print(f"Skipping (already exists): {slide_name}")
        return 0

    t_start = time.time()
    slide = openslide.OpenSlide(slide_path)
    w, h = slide.dimensions

    tissue_mask, thumb_shape = get_tissue_mask(slide)
    thumb_h, thumb_w = thumb_shape
    scale_x = w / thumb_w
    scale_y = h / thumb_h
    mask_patch_w = int(PATCH_SIZE / scale_x)
    mask_patch_h = int(PATCH_SIZE / scale_y)

    coords = []
    for y in range(0, h - PATCH_SIZE, STRIDE):
        for x in range(0, w - PATCH_SIZE, STRIDE):
            mx = int(x / scale_x)
            my = int(y / scale_y)
            mx_end = min(mx + mask_patch_w, thumb_w)
            my_end = min(my + mask_patch_h, thumb_h)
            region = tissue_mask[my:my_end, mx:mx_end]
            if region.size > 0 and region.mean() / 255 >= TISSUE_THRESHOLD:
                coords.append((x, y))

    slide.close()

    if len(coords) == 0:
        print(f"No tissue found: {slide_name}")
        return 0

    with h5py.File(output_path, "w") as f:
        f.create_dataset("coords", data=np.array(coords, dtype=np.int32))
        f.attrs["slide_name"] = slide_name
        f.attrs["patch_size"] = PATCH_SIZE
        f.attrs["patch_level"] = PATCH_LEVEL
        f.attrs["patch_count"] = len(coords)
        f.attrs["slide_path"] = slide_path

    t_elapsed = time.time() - t_start
    print(f"Done: {slide_name}")
    print(f"  Coords: {len(coords)} | Time: {t_elapsed:.1f} sec")
    return t_elapsed

svs_files = []
for root, dirs, files in os.walk(WSI_DIR):
    for f in files:
        if f.endswith(".svs"):
            svs_files.append(os.path.join(root, f))

print(f"Total SVS files: {len(svs_files)}")
print("-" * 60)

total_start = time.time()
times = []

for i, svs_path in enumerate(svs_files):
    print(f"\n[{i+1}/{len(svs_files)}] Processing: {os.path.basename(svs_path)}")
    try:
        elapsed = extract_coords(svs_path)
        if elapsed > 0:
            times.append(elapsed)
            avg = np.mean(times)
            remaining = avg * (len(svs_files) - (i + 1))
            print(f"  Avg per slide: {avg:.1f} sec | Est. remaining: {remaining/60:.1f} min")
    except Exception as e:
        print(f"  Error: {e}")

total_elapsed = time.time() - total_start
print("\n" + "=" * 60)
print(f"Coord extraction complete! Total time: {total_elapsed/60:.1f} min")