import os
import h5py
import torch
import numpy as np
import openslide
from pathlib import Path
from tqdm import tqdm
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from huggingface_hub import login

_BASE       = Path(__file__).parent.resolve()
HF_TOKEN    = os.environ.get("HF_TOKEN", "")
PATCHES_DIR = str(_BASE / "patches")
OUTPUT_DIR  = str(_BASE / "features_uni2")
BATCH_SIZE  = 128
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"


def load_uni2_model(token):
    from huggingface_hub import hf_hub_download
    login(token=token)

    local_dir = str(Path.home() / ".cache" / "huggingface" / "hub" / "models--MahmoodLab--UNI2-h" / "snapshots" / "local")
    os.makedirs(local_dir, exist_ok=True)
    ckpt_path = os.path.join(local_dir, "pytorch_model.bin")

    if not os.path.exists(ckpt_path):
        print("Downloading UNI2-h weights...")
        ckpt_path = hf_hub_download(
            "MahmoodLab/UNI2-h",
            filename="pytorch_model.bin",
            local_dir=local_dir,
        )
    else:
        print(f"Using cached weights: {ckpt_path}")

    timm_kwargs = {
        "model_name": "vit_giant_patch14_224",
        "img_size": 224,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": timm.layers.SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }

    model = timm.create_model(pretrained=False, **timm_kwargs)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"Model loaded from local checkpoint. Device: {DEVICE}")
    return model.to(DEVICE)


def get_transform(model):
    return create_transform(**resolve_data_config(model.pretrained_cfg, model=model))


def extract_features_for_slide(model, transform, h5_path, output_path, slide_idx, total_slides):
    with h5py.File(h5_path, "r") as f:
        coords      = f["coords"][:]
        patch_size  = int(f.attrs["patch_size"])
        patch_level = int(f.attrs["patch_level"])
        slide_path  = f.attrs["slide_path"]

    try:
        slide = openslide.OpenSlide(slide_path)
    except Exception as e:
        print(f"Cannot open SVS: {slide_path} - {e}")
        return False

    n_patches = len(coords)
    n_batches = (n_patches + BATCH_SIZE - 1) // BATCH_SIZE
    all_features = []

    slide_name_short = h5_path.stem[:35]
    inner_bar = tqdm(
        range(0, n_patches, BATCH_SIZE),
        total=n_batches,
        desc=f"  Slide {slide_idx}/{total_slides} | {slide_name_short}",
        unit="batch",
        leave=True,
    )

    for start in inner_bar:
        batch_coords = coords[start : start + BATCH_SIZE]
        patches = []

        for (x, y) in batch_coords:
            try:
                patch = slide.read_region(
                    (int(x), int(y)), patch_level, (patch_size, patch_size)
                ).convert("RGB")
                patches.append(transform(patch))
            except Exception:
                patches.append(torch.zeros(3, 224, 224))

        batch_tensor = torch.stack(patches).to(DEVICE)

        with torch.no_grad():
            feats = model(batch_tensor)

        all_features.append(feats.cpu().numpy())

        patches_done = min(start + BATCH_SIZE, n_patches)
        inner_bar.set_postfix(patches=f"{patches_done}/{n_patches}")

    slide.close()

    features = np.concatenate(all_features, axis=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as f:
        f.create_dataset("features", data=features, compression="gzip")
        f.create_dataset("coords",   data=coords,   compression="gzip")
        f.attrs["slide_path"]  = slide_path
        f.attrs["patch_size"]  = patch_size
        f.attrs["patch_level"] = patch_level
        f.attrs["model"]       = "UNI2-h"
        f.attrs["feat_dim"]    = features.shape[1]
        f.attrs["n_patches"]   = features.shape[0]

    return True


def main():
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN not set. Run: set HF_TOKEN=hf_xxxxx")

    model     = load_uni2_model(HF_TOKEN)
    transform = get_transform(model)

    patches_dir = Path(PATCHES_DIR)
    output_dir  = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    h5_files = sorted(patches_dir.glob("*.h5"))
    total    = len(h5_files)
    print(f"Found {total} slides\n")

    success, failed = 0, []

    for idx, h5_path in enumerate(h5_files, start=1):
        out_path = output_dir / h5_path.name

        if out_path.exists():
            tqdm.write(f"[{idx}/{total}] Skipped (already exists): {h5_path.name}")
            success += 1
            continue

        tqdm.write(f"\n[{idx}/{total}] Processing: {h5_path.name}")
        ok = extract_features_for_slide(model, transform, h5_path, out_path, idx, total)

        if ok:
            with h5py.File(out_path, "r") as f:
                n = f["features"].shape[0]
                d = f["features"].shape[1]
            tqdm.write(f"  Done: {n} patches x {d} dim -> {out_path.name}")
            success += 1
        else:
            tqdm.write(f"  Failed: {h5_path.name}")
            failed.append(h5_path.name)

    print(f"\nCompleted: {success}/{total}")
    if failed:
        print(f"Failed: {failed}")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()