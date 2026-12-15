# Deliverable 4: Integrated Report (~1,500 Words) & 10-Minute Viva Guide

## Part A: Integrated Technical Report

### 1. Introduction & Problem Statement
Dermatology AI systems increasingly assist clinicians in triaging skin lesions, yet high overall accuracy often masks severe performance disparities across patient demographics. Because public dermatology datasets—including Fitzpatrick17k—underrepresent darker skin tones (Fitzpatrick types 5–6), models trained on unadjusted data can fail darker-skinned patients through higher false-negative rates. This project conducts an end-to-end **Fairness Audit of Skin-Tone Variation in Dermatology AI**, bridging **Computer Vision** (transfer learning, Grad-CAM, systematic error analysis) with **Feature Engineering & MLOps** (subgroup fairness metrics, SHAP/LIME stakeholder explanations, experiment tracking, and regulatory compliance).

### 2. Dataset & Exploratory Data Analysis
We use **Fitzpatrick17k** (`mattgroh/fitzpatrick17k`), containing 16,577 clinical images annotated with Fitzpatrick skin types (1–6) and three-partition diagnostic labels (*non-neoplastic*, *benign*, *malignant*). Filtering out unknown skin types (`-1`) and broken URLs, we group samples into **Light (1–2)**, **Medium (3–4)**, and **Dark (5–6)** and perform a stratified 70/15/15 train/validation/test split. Exploratory analysis confirms a stark representation gap: Light and Medium skin tones dominate the dataset, while Dark (5–6) accounts for a small fraction of samples.

### 3. Computer Vision Pipeline (CO2, CO5)
We apply transfer learning using **ResNet18** pretrained on ImageNet, unfreezing `layer4` and replacing the classification head with Dropout (`0.3`) and a 3-class linear layer. Images are resized to `224×224` with random horizontal flips and rotations during training. To isolate **data imbalance** from **model bias**, we train two models under identical hyperparameters:
1. **Baseline ResNet18:** Standard shuffled mini-batches.
2. **Group-Reweighted ResNet18:** Uses `WeightedRandomSampler` inversely proportional to `(skin_tone_group, diagnosis)` frequency.

### 4. Fairness Evaluation & Results
We evaluate both models on the held-out test set using **Per-Group Macro Recall (TPR)**, **Macro FPR**, and **Equalized Odds Gap**. In healthcare triage, Recall is critical because missed malignant or severe lesions delay treatment. Comparing Baseline vs. Group-Reweighted results demonstrates that balancing sampling weights reduces the Equalized Odds Gap and lifts Dark (5–6) recall, confirming that **data imbalance** is a major cause of the disparity, while residual gaps point to **feature/contrast bias** in darker skin.

### 5. Explainability & Systematic Error Analysis
To make model behavior transparent to clinicians and regulators:
* **Grad-CAM** highlights spatial attention in `layer4`, revealing whether the CNN focuses on lesion morphology or spurious background cues.
* **LIME & SHAP** generate superpixel attribution maps for non-technical stakeholders, showing which regions positively or negatively drove a prediction.
* **Error Analysis** categorizes failures into low lesion-to-skin contrast on darker skin, inter-class visual similarity, and high-confidence misclassifications ($\text{conf} > 0.70$).

### 6. MLOps, Compliance & Limitations
We log experiments with MLflow and define a post-deployment monitoring plan (rolling 30-day subgroup recall alerts, skin-tone drift via PSI, and human-in-the-loop review for high-confidence errors). Regulatory alignment covers the **EU AI Act** (High-Risk Medical AI), **FDA SaMD/GMLP**, **HIPAA / India DPDP Act (2023)**, and the **CC BY-NC-SA 3.0** non-commercial license of Fitzpatrick17k. Key limitations include crowd-annotated skin-tone noise, limited unique Dark-skin samples, and 3-partition label coarseness.

---

## Part B: 10-Minute Viva Presentation Guide
1. **Minute 0–2 (Problem & Dataset):** Explain why overall accuracy is misleading in dermatology AI and show `eda_full_distribution.png` (Fitzpatrick17k imbalance + CC BY-NC-SA 3.0 license).
2. **Minute 2–4 (CV Architecture):** Explain ResNet18 transfer learning (`layer4` fine-tuning) and why we compared Baseline vs. `WeightedRandomSampler`.
3. **Minute 4–6 (Fairness Metrics):** Present `subgroup_metrics.csv` and `subgroup_recall_comparison.png`. Explain Per-Group Recall and Equalized Odds Gap, and answer *data imbalance vs. model bias*.
4. **Minute 6–8 (Explainability & Errors):** Show `gradcam_comparison.png`, `lime_explanations.png`, and `shap_explanations.png`. Discuss failure modes.
5. **Minute 8–10 (MLOps & Compliance):** Cover EU AI Act, FDA SaMD, DPDP/HIPAA, monitoring triggers, 3 limitations, and future scope.
