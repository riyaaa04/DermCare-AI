"""
02_train_eval.py
Trains transfer-learning CNNs (Baseline vs. Group-Reweighted) on Fitzpatrick17k,
logs experiments to MLflow, and computes per-group Recall & Equalized Odds Gap.
"""

import argparse
import os
import random

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DermDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_to_idx: dict, transform=None):
        self.df = df.reset_index(drop=True)
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.label_to_idx[row["three_partition_label"]]
        return img, label, row["skin_tone_group"], row["md5hash"]


def build_model(num_classes: int):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze layer4 and fc for fine-tuning
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def train_model(model, train_loader, val_loader, device, epochs=6, lr=3e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4
    )
    best_val_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for imgs, labels, _, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for imgs, labels, _, _ in val_loader:
                imgs = imgs.to(device)
                preds = model(imgs).argmax(dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(labels.numpy())

        val_acc = accuracy_score(val_targets, val_preds)
        print(f"  Epoch {epoch+1}/{epochs} | Train Loss: {train_loss/len(train_loader.dataset):.4f} | Val Acc: {val_acc:.4f}")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


def compute_fairness_metrics(df_preds: pd.DataFrame, model_name: str):
    groups = ["Light (1-2)", "Medium (3-4)", "Dark (5-6)"]
    rows = []
    for g in groups:
        gdf = df_preds[df_preds["skin_tone_group"] == g]
        y_true = gdf["y_true"].values
        y_pred = gdf["y_pred"].values
        rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
        prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        acc = accuracy_score(y_true, y_pred)

        # Macro-averaged FPR across classes (one-vs-rest)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        fprs = []
        for c in range(3):
            fp = cm[:, c].sum() - cm[c, c]
            tn = cm.sum() - cm[c, :].sum() - cm[:, c].sum() + cm[c, c]
            fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
        macro_fpr = float(np.mean(fprs))

        rows.append({
            "model": model_name,
            "skin_tone_group": g,
            "n_samples": len(gdf),
            "accuracy": round(acc, 4),
            "macro_recall_tpr": round(rec, 4),
            "macro_precision": round(prec, 4),
            "macro_fpr": round(macro_fpr, 4),
        })

    res_df = pd.DataFrame(rows)
    tpr_gap = res_df["macro_recall_tpr"].max() - res_df["macro_recall_tpr"].min()
    fpr_gap = res_df["macro_fpr"].max() - res_df["macro_fpr"].min()
    eo_gap = max(tpr_gap, fpr_gap)
    res_df["equalized_odds_gap"] = round(eo_gap, 4)
    return res_df


def evaluate_test(model, test_loader, device, model_name: str):
    model.eval()
    records = []
    with torch.no_grad():
        for imgs, labels, groups, md5s in test_loader:
            imgs = imgs.to(device)
            probs = torch.softmax(model(imgs), dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            for i in range(len(labels)):
                records.append({
                    "model": model_name,
                    "md5hash": md5s[i],
                    "skin_tone_group": groups[i],
                    "y_true": int(labels[i]),
                    "y_pred": int(preds[i]),
                    "conf": float(probs[i, preds[i]]),
                })
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/clean_metadata.csv")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")

    df = pd.read_csv(args.csv)
    labels_sorted = sorted(df["three_partition_label"].unique())
    label_to_idx = {lbl: i for i, lbl in enumerate(labels_sorted)}
    print("Label mapping:", label_to_idx)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    train_ds = DermDataset(train_df, label_to_idx, train_tf)
    val_ds = DermDataset(val_df, label_to_idx, eval_tf)
    test_ds = DermDataset(test_df, label_to_idx, eval_tf)

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    mlflow.set_experiment("Fitzpatrick17k_Fairness_Audit")
    all_metrics = []
    all_preds = []

    # 1. Baseline Model
    print("\n--- Training Baseline ResNet18 ---")
    with mlflow.start_run(run_name="baseline_resnet18"):
        mlflow.log_params({"model": "resnet18", "strategy": "baseline", "epochs": args.epochs})
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        model_base = build_model(len(labels_sorted)).to(device)
        model_base = train_model(model_base, train_loader, val_loader, device, epochs=args.epochs)
        torch.save(model_base.state_dict(), "outputs/models/baseline_resnet18.pt")

        preds_base = evaluate_test(model_base, test_loader, device, "baseline")
        metrics_base = compute_fairness_metrics(preds_base, "baseline")
        mlflow.log_metric("equalized_odds_gap", metrics_base["equalized_odds_gap"].iloc[0])
        all_metrics.append(metrics_base)
        all_preds.append(preds_base)

    # 2. Reweighted Model (Group x Class Balanced Sampler)
    print("\n--- Training Group-Reweighted ResNet18 ---")
    with mlflow.start_run(run_name="reweighted_resnet18"):
        mlflow.log_params({"model": "resnet18", "strategy": "group_reweighted", "epochs": args.epochs})
        strat_counts = train_df["strat_key"].value_counts().to_dict()
        sample_weights = [1.0 / strat_counts[k] for k in train_df["strat_key"]]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader_rw = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)

        model_rw = build_model(len(labels_sorted)).to(device)
        model_rw = train_model(model_rw, train_loader_rw, val_loader, device, epochs=args.epochs)
        torch.save(model_rw.state_dict(), "outputs/models/reweighted_resnet18.pt")

        preds_rw = evaluate_test(model_rw, test_loader, device, "reweighted")
        metrics_rw = compute_fairness_metrics(preds_rw, "reweighted")
        mlflow.log_metric("equalized_odds_gap", metrics_rw["equalized_odds_gap"].iloc[0])
        all_metrics.append(metrics_rw)
        all_preds.append(preds_rw)

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    preds_df = pd.concat(all_preds, ignore_index=True)
    metrics_df.to_csv("outputs/subgroup_metrics.csv", index=False)
    preds_df.to_csv("outputs/predictions.csv", index=False)

    print("\n=== Subgroup Performance & Equalized Odds Gap ===")
    print(metrics_df.to_string(index=False))

    # Plot Subgroup Recall Comparison
    plt.figure(figsize=(8, 5))
    sns.barplot(data=metrics_df, x="skin_tone_group", y="macro_recall_tpr", hue="model")
    plt.title("Per-Group Macro Recall (TPR) by Skin Tone: Baseline vs. Reweighted")
    plt.xlabel("Fitzpatrick Skin Tone Group")
    plt.ylabel("Macro Recall (TPR)")
    plt.ylim(0, 1.0)
    plt.legend(title="Model")
    plt.tight_layout()
    plt.savefig("outputs/figures/subgroup_recall_comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
