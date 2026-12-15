# Deliverable 3: Compliance Recommendations & Monitoring Plan

## 1. Applicable Regulations & Policies
| Regulation / Policy | Applicability to Dermatology AI | Required Action / Decision |
| :--- | :--- | :--- |
| **EU AI Act (High-Risk Medical AI)** | Diagnostic/triage dermatology AI is classified as High-Risk. | Mandate pre-deployment subgroup fairness testing (Equalized Odds & Per-group Recall) and human-in-the-loop oversight. |
| **FDA SaMD / GMLP** | Software as a Medical Device requires clinical validation across representative demographics. | Document skin-tone distribution in training/test sets; block deployment if Dark (5–6) recall falls below clinical safety threshold. |
| **HIPAA / India DPDP Act (2023)** | Clinical skin images are sensitive personal health data. | Anonymize metadata, strip EXIF/patient identifiers, and enforce encrypted storage + explicit consent for inference. |
| **Fitzpatrick17k License (CC BY-NC-SA 3.0)** | Metadata is CC BY-NC-SA 3.0; source images (DermaAmin, Atlas Dermatologico) are non-commercial. | Restrict model & weights to **academic/research use only**; commercial deployment requires re-licensing or new clinical data collection. |

## 2. MLOps Monitoring & Drift Triggers (Post-Deployment)
1. **Subgroup Recall Alert:** Trigger automated alert if rolling 30-day Macro Recall for any Fitzpatrick group drops by $> 5\%$ or Equalized Odds Gap exceeds $0.10$.
2. **Skin-Tone Distribution Drift:** Monitor incoming inference skin-tone estimates (e.g., Individual Typology Angle / ITA) using Population Stability Index (PSI $> 0.2$).
3. **Confidence Calibration:** Flag high-confidence errors ($\text{conf} > 0.70$) for dermatologist review and active-learning relabeling.

## 3. Limitations, Deployment Constraints & Future Scope
* **Limitations (3+):**
  1. **Label Noise & Subjective Skin-Tone Annotation:** Fitzpatrick scale labels in Fitzpatrick17k are crowd/centaur-annotated from clinical photos, which can vary with lighting and camera white balance.
  2. **Severe Dark-Skin Underrepresentation:** Even with reweighting, fewer unique Dark (5–6) samples limit feature diversity.
  3. **3-Partition Granularity:** Grouping into 3 broad classes (*non-neoplastic*, *benign*, *malignant*) masks fine-grained disease disparities.
* **Deployment Constraints:** Non-commercial dataset license; requires dermatologist-in-the-loop (decision support only, never autonomous diagnosis).
* **Future Scope:** Collect prospectively balanced multi-center clinical datasets, use ITA-based continuous skin-tone estimation, and evaluate fairness-aware losses (e.g., Group DRO).
