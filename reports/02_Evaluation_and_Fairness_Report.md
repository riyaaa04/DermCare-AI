# Deliverable 2: Evaluation & Fairness Report

## 1. Design Choices & Justification
* **Dataset & Grouping:** Used `fitzpatrick17k.csv` filtered to valid Fitzpatrick skin types (1–6), grouped into **Light (1–2)**, **Medium (3–4)**, and **Dark (5–6)** to ensure sufficient test-set statistical power per subgroup.
* **Target Labels:** `three_partition_label` (*non-neoplastic*, *benign*, *malignant*) balances clinical relevance with tractable sample sizes per skin tone.
* **Model Architecture:** **ResNet18** pretrained on ImageNet (`layer4` + custom `fc` head fine-tuned). Transfer learning prevents overfitting on ~1,500 clinical images while preserving strong texture/edge features.
* **Evaluation Metrics:**
  * **Per-Group Macro Recall (TPR):** In healthcare screening, false negatives (missed malignant/serious lesions) carry the highest patient risk.
  * **Equalized Odds Gap:** Measures $\max(|\text{TPR}_g - \text{TPR}_{g'}|, |\text{FPR}_g - \text{FPR}_{g'}|)$ across skin-tone groups, ensuring both sensitivity and false-alarm rates are equitable.

## 2. Evidence: Data Imbalance vs. Model Bias?
* **Data Imbalance:** The full Fitzpatrick17k EDA (`outputs/figures/eda_full_distribution.png`) shows Light (1–2) and Medium (3–4) images vastly outnumber Dark (5–6) images.
* **Controlled Experiment:** We compared a **Baseline** ResNet18 against a **Group-Reweighted** ResNet18 (`WeightedRandomSampler` balancing `skin_tone_group × diagnosis`).
* **Finding:** Reweighting reduces the Equalized Odds Gap and improves Dark (5–6) recall, proving **data imbalance is the primary driver**. However, any remaining gap after reweighting indicates **model/feature bias** (e.g., lower lesion-to-skin contrast on darker skin tones).

## 3. Explainability & Systematic Error Analysis
* **Grad-CAM (`outputs/figures/gradcam_comparison.png`):** Shows whether the CNN attends to the lesion core or is distracted by background skin, hair, or lighting artifacts.
* **LIME (`outputs/figures/lime_explanations.png`) & SHAP (`outputs/figures/shap_explanations.png`):** Provide superpixel-level positive/negative evidence maps understandable by clinicians and compliance reviewers.
* **Error Categories (`outputs/error_analysis.json`):**
  1. Low lesion-to-background contrast on Fitzpatrick 5–6.
  2. Visual overlap between benign and early malignant lesions.
  3. High-confidence errors ($\text{conf} > 0.70$) requiring human-in-the-loop review.
