"""
03_explainability.py
Generates Grad-CAM, LIME, and SHAP explanations across skin-tone groups,
and performs systematic error analysis on misclassified test cases.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from lime import lime_image
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from skimage.segmentation import mark_boundaries
from torchvision import models, transforms


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(weights_path: str, num_classes: int, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes),
    )
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()
    return model


def main():
    os.makedirs("outputs/figures", exist_ok=True)
    device = get_device()

    meta_df = pd.read_csv("data/clean_metadata.csv")
    preds_df = pd.read_csv("outputs/predictions.csv")
    base_preds = preds_df[preds_df["model"] == "baseline"].merge(
        meta_df[["md5hash", "image_path", "three_partition_label", "label"]], on="md5hash"
    )

    labels_sorted = sorted(meta_df["three_partition_label"].unique())
    model = load_model("outputs/models/baseline_resnet18.pt", len(labels_sorted), device)

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # 1. Systematic Error Analysis
    errors = base_preds[base_preds["y_true"] != base_preds["y_pred"]].copy()
    error_summary = {
        "total_test_samples": int(len(base_preds)),
        "total_errors": int(len(errors)),
        "error_rate_by_skin_tone": (
            base_preds.assign(is_err=base_preds["y_true"] != base_preds["y_pred"])
            .groupby("skin_tone_group")["is_err"]
            .mean()
            .round(4)
            .to_dict()
        ),
        "high_confidence_errors_gt_0.7": int((errors["conf"] > 0.7).sum()),
        "confusion_pairs": (
            errors.groupby(["y_true", "y_pred"]).size().reset_index(name="count").to_dict(orient="records")
        ),
    }
    with open("outputs/error_analysis.json", "w") as f:
        json.dump(error_summary, f, indent=2)
    print("Error analysis summary:", json.dumps(error_summary, indent=2))

    # Pick 1 sample per skin-tone group (preferring misclassified if available)
    samples = []
    for grp in ["Light (1-2)", "Medium (3-4)", "Dark (5-6)"]:
        g_err = errors[errors["skin_tone_group"] == grp]
        if len(g_err) > 0:
            samples.append(g_err.iloc[0])
        else:
            samples.append(base_preds[base_preds["skin_tone_group"] == grp].iloc[0])

    # 2. Grad-CAM across skin tones
    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i, row in enumerate(samples):
        pil_img = Image.open(row["image_path"]).convert("RGB").resize((224, 224))
        rgb_img = np.float32(pil_img) / 255.0
        input_tensor = eval_tf(pil_img).unsqueeze(0).to(device)
        targets = [ClassifierOutputTarget(int(row["y_pred"]))]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
        vis = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        axes[0, i].imshow(pil_img)
        axes[0, i].set_title(f"{row['skin_tone_group']}\nTrue: {labels_sorted[int(row['y_true'])]}")
        axes[0, i].axis("off")

        axes[1, i].imshow(vis)
        axes[1, i].set_title(f"Grad-CAM | Pred: {labels_sorted[int(row['y_pred'])]} ({row['conf']:.2f})")
        axes[1, i].axis("off")

    plt.suptitle("Grad-CAM Spatial Attention Across Fitzpatrick Skin Tones", fontsize=14)
    plt.tight_layout()
    plt.savefig("outputs/figures/gradcam_comparison.png", dpi=150)
    plt.close()

    # 3. LIME Explanations for Stakeholders
    def predict_fn(images_np):
        batch = torch.stack([eval_tf(Image.fromarray(img.astype(np.uint8))) for img in images_np]).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(batch), dim=1).cpu().numpy()
        return probs

    explainer = lime_image.LimeImageExplainer()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for i, row in enumerate(samples):
        pil_img = Image.open(row["image_path"]).convert("RGB").resize((224, 224))
        img_np = np.array(pil_img)
        explanation = explainer.explain_instance(
            img_np, predict_fn, top_labels=1, hide_color=0, num_samples=200
        )
        temp, mask = explanation.get_image_and_mask(
            explanation.top_labels[0], positive_only=True, num_features=5, hide_rest=False
        )
        axes[i].imshow(mark_boundaries(temp / 255.0, mask))
        axes[i].set_title(f"LIME: {row['skin_tone_group']}\nPred: {labels_sorted[int(row['y_pred'])]}")
        axes[i].axis("off")

    plt.suptitle("LIME Superpixel Explanations (Green = Positive Evidence)", fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/figures/lime_explanations.png", dpi=150)
    plt.close()

    # 4. SHAP PartitionExplainer (Stakeholder-friendly)
    sample_imgs = np.stack([
        np.array(Image.open(r["image_path"]).convert("RGB").resize((224, 224))) for r in samples
    ])
    masker = shap.maskers.Image("blur(32,32)", sample_imgs[0].shape)
    shap_explainer = shap.Explainer(predict_fn, masker, output_names=labels_sorted)
    shap_values = shap_explainer(sample_imgs, max_evals=100, batch_size=16, outputs=shap.Explanation.argsort.flip[:1])
    shap.image_plot(shap_values.values[..., 0], pixel_values=sample_imgs, show=False)
    plt.savefig("outputs/figures/shap_explanations.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved Grad-CAM, LIME, and SHAP figures to outputs/figures/")


if __name__ == "__main__":
    main()
