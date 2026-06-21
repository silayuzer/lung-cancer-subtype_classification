import os
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.optim.lr_scheduler import CosineAnnealingLR

from cross_modal_fusion import CrossModalFusion, SupConLoss
from dataset import PairedFeatureDataset, load_paired_patients

_BASE = Path(__file__).parent.resolve()
PROJECT_DIR = str(_BASE)
WSI_FEAT_DIR = str(_BASE / "features_uni2")
CT_FEAT_DIR = str(_BASE / "features_ct")
PAIRED_TSV = str(_BASE / "paired_patients.tsv")
RESULTS_DIR = str(_BASE / "ablation_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CLASS_WEIGHTS = torch.tensor([19.0 / 8.0, 1.0], device=DEVICE)
LR = 1e-4
EPOCHS = 40
PATIENCE = 8
LAMBDA2 = 0.3


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)


def collate_fn(batch):
    wsi_patches, ct_feats, labels, pids, coords = zip(*batch)
    return list(wsi_patches), torch.stack(ct_feats), torch.stack(labels), list(pids), list(coords)


class CTOnlyModel(nn.Module):
    def __init__(self, ct_dim=768, hidden=256, num_classes=2, dropout=0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ct_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, wsi_patches, ct):
        return self.net(ct), None, None


class WSIOnlyModel(nn.Module):
    def __init__(self, wsi_dim=1536, hidden=512, num_classes=2, dropout=0.15, abmil_hidden=256, abmil_dropout=0.25):
        super().__init__()
        from cross_modal_fusion import ABMILAttention
        self.abmil = ABMILAttention(wsi_dim, abmil_hidden, abmil_dropout)
        self.net = nn.Sequential(
            nn.Linear(wsi_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, wsi_patches, ct):
        wsi_slide, _ = self.abmil(wsi_patches)
        return self.net(wsi_slide), None, None


class LateFusionModel(nn.Module):
    def __init__(self, wsi_dim=1536, ct_dim=768, hidden=512, num_classes=2, dropout=0.15, abmil_hidden=256, abmil_dropout=0.25):
        super().__init__()
        from cross_modal_fusion import ABMILAttention
        self.abmil = ABMILAttention(wsi_dim, abmil_hidden, abmil_dropout)
        self.net = nn.Sequential(
            nn.Linear(wsi_dim + ct_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, wsi_patches, ct):
        wsi_slide, _ = self.abmil(wsi_patches)
        return self.net(torch.cat([wsi_slide.squeeze(0), ct.squeeze(0)], dim=-1).unsqueeze(0)), None, None


MODELS = {
    "CT-only":      lambda: CTOnlyModel(),
    "WSI-only":     lambda: WSIOnlyModel(),
    "Late-Fusion":  lambda: LateFusionModel(),
    "Cross-Modal":  lambda: CrossModalFusion(wsi_dim=1536, ct_dim=768, fusion_dim=512, abmil_hidden=256,
                                              num_heads=8, num_fusion_layers=2, num_classes=2,
                                              dropout=0.15, abmil_dropout=0.25),
}


def train_eval_loo(model_fn, patient_ids, labels, full_dataset):
    n = len(patient_ids)
    loo_preds, loo_labels = [], []
    con_loss_fn = SupConLoss(temperature=0.07)

    for test_idx in range(n):
        train_indices = [i for i in range(n) if i != test_idx]
        train_set = Subset(full_dataset, train_indices)
        test_set = Subset(full_dataset, [test_idx])

        train_loader = DataLoader(train_set, batch_size=min(4, len(train_set)),
                                  shuffle=True, collate_fn=collate_fn, drop_last=False)
        test_loader = DataLoader(test_set, batch_size=1, shuffle=False, collate_fn=collate_fn)

        model = model_fn().to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
        ce_loss = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)

        best_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(EPOCHS):
            model.train()
            ep_loss = 0.0
            for wsi_list, ct, lbl, _, _ in train_loader:
                ct, lbl = ct.to(DEVICE), lbl.to(DEVICE)
                optimizer.zero_grad()
                batch_logits, batch_z1, batch_z2 = [], [], []
                for i, wsi_patches in enumerate(wsi_list):
                    wsi_patches = wsi_patches.to(DEVICE)
                    out = model(wsi_patches, ct[i].unsqueeze(0))
                    batch_logits.append(out[0])
                    if out[1] is not None:
                        batch_z1.append(out[1])
                        batch_z2.append(out[2])
                logits = torch.cat(batch_logits, dim=0)
                loss = ce_loss(logits, lbl)
                if batch_z1:
                    z1 = torch.cat(batch_z1, dim=0)
                    z2 = torch.cat(batch_z2, dim=0)
                    loss = loss + LAMBDA2 * con_loss_fn(z1, z2, lbl)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item()
            scheduler.step()

            if ep_loss < best_loss:
                best_loss = ep_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            for wsi_list, ct, lbl, _, _ in test_loader:
                ct = ct.to(DEVICE)
                wsi_patches = wsi_list[0].to(DEVICE)
                logits, _, _ = model(wsi_patches, ct[0].unsqueeze(0))
                pred = logits.argmax(-1).item()
                loo_preds.append(pred)
                loo_labels.append(lbl[0].item())

    acc = float(accuracy_score(loo_labels, loo_preds))
    f1 = float(f1_score(loo_labels, loo_preds, average="weighted", zero_division=0))
    cm = confusion_matrix(loo_labels, loo_preds).tolist()
    return acc, f1, cm


def run_ablation():
    patient_ids, labels, wsi_h5s = load_paired_patients(PAIRED_TSV)
    full_dataset = PairedFeatureDataset(patient_ids, labels, wsi_h5s, WSI_FEAT_DIR, CT_FEAT_DIR)

    ablation_results = {}
    for name, model_fn in MODELS.items():
        print(f"\n[Ablation] Running: {name}")
        acc, f1, cm = train_eval_loo(model_fn, patient_ids, labels, full_dataset)
        ablation_results[name] = {"accuracy": acc, "f1_weighted": f1, "confusion_matrix": cm}
        print(f"  Accuracy={acc:.4f}  F1={f1:.4f}")

    print("\n=== Ablation Summary ===")
    print(f"{'Model':<20} {'Accuracy':>10} {'F1 (wtd)':>10}")
    for name, res in ablation_results.items():
        print(f"{name:<20} {res['accuracy']:>10.4f} {res['f1_weighted']:>10.4f}")

    with open(os.path.join(RESULTS_DIR, "ablation_results.json"), "w") as f:
        json.dump(ablation_results, f, indent=2, cls=NpEncoder)
    print(f"\nSaved to {RESULTS_DIR}\\ablation_results.json")


if __name__ == "__main__":
    run_ablation()