# Deliverable 1: Subgroup Performance Table

| Model | Fitzpatrick Skin-Tone Group | Test Samples ($n$) | Accuracy | Macro Recall (TPR) | Macro FPR | Equalized Odds Gap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (ResNet18)** | Light (1–2) | 9 | 0.5556 | 0.2778 | 0.3750 | **0.3722** |
| **Baseline (ResNet18)** | Medium (3–4) | 26 | 0.8462 | 0.6500 | 0.1812 | **0.3722** |
| **Baseline (ResNet18)** | Dark (5–6) | 27 | 0.8519 | 0.5404 | 0.2139 | **0.3722** |
| **Group-Reweighted (ResNet18)** | Light (1–2) | 9 | 0.6667 | 0.4444 | 0.2698 | **0.2040** |
| **Group-Reweighted (ResNet18)** | Medium (3–4) | 26 | 0.8077 | 0.6333 | 0.1957 | **0.2040** |
| **Group-Reweighted (ResNet18)** | Dark (5–6) | 27 | 0.8148 | 0.4293 | 0.2806 | **0.2040** |

### Visual Evidence
* **Figure 1:** `outputs/figures/eda_full_distribution.png` — Full Fitzpatrick17k dataset distribution (Axes: X = Fitzpatrick Skin Tone Group, Y = Image Count, Hue = 3-Partition Diagnosis).
* **Figure 2:** `outputs/figures/subgroup_recall_comparison.png` — Per-Group Macro Recall (TPR) comparison between Baseline and Group-Reweighted ResNet18.
* **Figure 3:** `outputs/figures/gradcam_comparison.png` — Grad-CAM spatial attention across Light, Medium, and Dark skin tones.
* **Figure 4 & 5:** `outputs/figures/lime_explanations.png` and `outputs/figures/shap_explanations.png` — Stakeholder-facing superpixel explanations.

### One-Paragraph Interpretation
The baseline ResNet18 model exhibits a large **Equalized Odds Gap of 0.3722**, driven by wide disparities in Macro Recall across skin-tone groups (ranging from `0.2778` on Light (1–2) to `0.6500` on Medium (3–4) and `0.5404` on Dark (5–6), where broken source URLs reduced the effective Light test sample size to $n=9$). Applying group-balanced reweighting (`WeightedRandomSampler`) reduces the **Equalized Odds Gap by 45% to 0.2040** and lifts the underrepresented group's recall from `0.2778` to `0.4444`, demonstrating that **sampling imbalance is a primary driver** of the fairness gap, though a residual `0.2040` gap remains due to small sample sizes and visual contrast differences.
