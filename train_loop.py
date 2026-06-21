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
RESULTS_DIR = str(_BASE / "fusion_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

LAMBDA1 = 1.0
LAMBDA2 = 0.3
LR = 1e-4
EPOCHS = 40
PATIENCE = 8
CLASS_WEIGHTS = torch.tensor([19.0 / 8.0, 1.0], device=DEVICE)


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)


def collate_fn(batch):
    wsi_patches, ct_feats, labels, pids, coords = zip(*batch)
    return list(wsi_patches), torch.stack(ct_feats), torch.stack(labels), list(pids), list(coords)


def train_epoch(model, loader, optimizer, ce_loss, con_loss):
    model.train()
    total_loss = 0.0
    for wsi_list, ct, labels, _, _ in loader:
        ct, labels = ct.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        batch_logits, batch_wsi_z, batch_ct_z = [], [], []
        for wsi_patches in wsi_list:
            wsi_patches = wsi_patches.to(DEVICE)
            logits, wsi_z, ct_z = model(wsi_patches, ct[len(batch_logits)].unsqueeze(0))
            batch_logits.append(logits)
            batch_wsi_z.append(wsi_z)
            batch_ct_z.append(ct_z)
        logits = torch.cat(batch_logits, dim=0)
        wsi_z = torch.cat(batch_wsi_z, dim=0)
        ct_z = torch.cat(batch_ct_z, dim=0)
        l_ce = ce_loss(logits, labels)
        l_con = con_loss(wsi_z, ct_z, labels)
        loss = LAMBDA1 * l_ce + LAMBDA2 * l_con
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for wsi_list, ct, labels, _, _ in loader:
        ct, labels = ct.to(DEVICE), labels.to(DEVICE)
        for i, wsi_patches in enumerate(wsi_list):
            wsi_patches = wsi_patches.to(DEVICE)
            logits, _, _ = model(wsi_patches, ct[i].unsqueeze(0))
            pred = logits.argmax(dim=-1).item()
            all_preds.append(pred)
            all_labels.append(labels[i].item())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return acc, f1, all_preds, all_labels


def run_loop_cv():
    patient_ids, labels, wsi_h5s = load_paired_patients(PAIRED_TSV)
    n = len(patient_ids)
    print(f"Loaded {n} paired patients | LUAD: {labels.count(0)} | LUSC: {labels.count(1)}")

    full_dataset = PairedFeatureDataset(patient_ids, labels, wsi_h5s, WSI_FEAT_DIR, CT_FEAT_DIR)

    loo_preds, loo_labels = [], []
    fold_metrics = []

    for test_idx in range(n):
        train_indices = [i for i in range(n) if i != test_idx]

        train_set = Subset(full_dataset, train_indices)
        test_set = Subset(full_dataset, [test_idx])

        train_loader = DataLoader(train_set, batch_size=min(4, len(train_set)), shuffle=True,
                                  collate_fn=collate_fn, drop_last=False)
        test_loader = DataLoader(test_set, batch_size=1, shuffle=False, collate_fn=collate_fn)

        model = CrossModalFusion(
            wsi_dim=1536, ct_dim=768, fusion_dim=512, abmil_hidden=256,
            num_heads=8, num_fusion_layers=2, num_classes=2, dropout=0.15, abmil_dropout=0.25,
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
        ce_loss = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)
        con_loss = SupConLoss(temperature=0.07)

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(EPOCHS):
            train_loss = train_epoch(model, train_loader, optimizer, ce_loss, con_loss)
            scheduler.step()
            if train_loss < best_val_loss:
                best_val_loss = train_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    break

        model.load_state_dict(best_state)
        acc, f1, preds, gt = evaluate(model, test_loader)
        loo_preds.extend(preds)
        loo_labels.extend(gt)

        fold_metrics.append({"fold": int(test_idx), "patient": patient_ids[test_idx],
                              "pred": int(preds[0]), "gt": int(gt[0])})
        print(f"[LOO {test_idx+1:02d}/{n}] patient={patient_ids[test_idx]} | pred={preds[0]} gt={gt[0]} | stopped at epoch {epoch+1}")

    overall_acc = float(accuracy_score(loo_labels, loo_preds))
    overall_f1 = float(f1_score(loo_labels, loo_preds, average="weighted", zero_division=0))
    cm = confusion_matrix(loo_labels, loo_preds).tolist()

    print(f"\n=== LOO-CV Results ===")
    print(f"Accuracy : {overall_acc:.4f}")
    print(f"F1 (wtd) : {overall_f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    torch.save(best_state, os.path.join(RESULTS_DIR, "best_model.pth"))
    print("Best model saved.")
    results = {"accuracy": overall_acc, "f1_weighted": overall_f1,
               "confusion_matrix": cm, "per_fold": fold_metrics}
    with open(os.path.join(RESULTS_DIR, "loop_cv_results.json"), "w") as f:
        json.dump(results, f, indent=2, cls=NpEncoder)
    print(f"\nResults saved to {RESULTS_DIR}\\loop_cv_results.json")
    return results


if __name__ == "__main__":
    run_loop_cv()