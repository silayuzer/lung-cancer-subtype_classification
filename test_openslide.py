import openslide
import os
from pathlib import Path

svs_path = str(Path(__file__).parent.resolve() / "wsi_data")

svs_files = []
for root, dirs, files in os.walk(svs_path):
    for f in files:
        if f.endswith(".svs"):
            svs_files.append(os.path.join(root, f))

print(f"Found SVS files: {len(svs_files)}")
print(f"First file: {svs_files[0]}")

slide = openslide.OpenSlide(svs_files[0])
print(f"Dimensions (level 0): {slide.dimensions}")
print(f"Level count: {slide.level_count}")
print(f"Level dimensions: {slide.level_dimensions}")
print(f"Downsample ratios: {slide.level_downsamples}")
slide.close()

print("OpenSlide installation successful!")