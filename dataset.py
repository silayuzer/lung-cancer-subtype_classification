import os
import h5py
import pandas as pd
import torch
from torch.utils.data import Dataset

LABEL_MAP = {"LUAD": 0, "LUSC": 1}
LABEL_FOLDER = {0: "LUAD", 1: "LUSC"}


class PairedFeatureDataset(Dataset):
    def __init__(self, patient_ids, labels, wsi_h5s, wsi_dir, ct_dir):
        self.patient_ids = patient_ids
        self.labels = labels
        self.wsi_patches = []
        self.wsi_coords = []
        self.ct_feats = []

        print("Preloading all features into RAM...")
        for pid, label, wsi_h5_name in zip(patient_ids, labels, wsi_h5s):
            if not wsi_h5_name.endswith(".h5"):
                wsi_h5_name = wsi_h5_name + ".h5"
            wsi_path = os.path.join(wsi_dir, wsi_h5_name)
            with h5py.File(wsi_path, "r") as f:
                patches = torch.tensor(f["features"][:], dtype=torch.float32)
                coords = torch.tensor(f["coords"][:], dtype=torch.long)

            subfolder = LABEL_FOLDER[label]
            ct_path = os.path.join(ct_dir, subfolder, f"{pid}.h5")
            with h5py.File(ct_path, "r") as f:
                ct_feat = torch.tensor(f["features"][:], dtype=torch.float32)
            if ct_feat.dim() > 1:
                ct_feat = ct_feat.mean(0)

            self.wsi_patches.append(patches)
            self.wsi_coords.append(coords)
            self.ct_feats.append(ct_feat)

        self.labels_tensor = torch.tensor(labels, dtype=torch.long)
        print(f"Loaded {len(patient_ids)} patients into RAM.")

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        return (
            self.wsi_patches[idx],
            self.ct_feats[idx],
            self.labels_tensor[idx],
            self.patient_ids[idx],
            self.wsi_coords[idx],
        )


def load_paired_patients(tsv_path):
    df = pd.read_csv(tsv_path, sep="\t")
    patient_ids = df["patient_id"].tolist()
    labels = [LABEL_MAP[s] for s in df["label"].tolist()]
    wsi_h5s = df["wsi_h5"].tolist()
    return patient_ids, labels, wsi_h5s