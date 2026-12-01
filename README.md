# TalentMatch AI — Resume & Job Description Suitability Engine

## Quick Start (Windows)

Double-click `start_project.bat`. It creates a virtual environment if needed, installs dependencies, and starts the Streamlit application in your browser.

An end-to-end, interpretable Machine Learning pipeline and Streamlit web application built for the **CampusPe AI/ML Internship Assignment** to evaluate candidate suitability (`Suitable`, `Partially Suitable`, `Unsuitable`) against job descriptions without relying on paid APIs.

---

## 1. Project Architecture & Repository Structure
```text
TalentMatch_AI/
├── dataset/
│   └── synthetic_dataset.csv       # 2,000 labeled Resume–JD pairs across 5 tech roles
├── models/
│   ├── best_model.joblib           # Serialized best classifier (Logistic Regression)
│   ├── feature_extractor.joblib    # Fitted TF-IDF + TruncatedSVD + domain extractor
│   ├── label_encoder.joblib        # Target label encoder
│   ├── model_comparison.csv        # Cross-validation & test benchmark metrics
│   └── test_predictions.csv        # Holdout test predictions for auditability
├── notebooks/
│   ├── eda.py                      # Exploratory Data Analysis script
│   └── plots/                      # Saved visualizations (Findings 1–5)
├── src/
│   ├── preprocessing.py            # Section parsing, regex extraction & missing-value flags
│   ├── feature_engineering.py      # Lexical, LSA semantic, skill-gap & qualification features
│   ├── train_model.py              # Leakage-free training & 4-model benchmark
│   ├── evaluate.py                 # Classification report, confusion matrix & error audit
│   └── predict.py                  # Callable predict(resume, job_description) API
├── app.py                          # Interactive Streamlit UI with PDF upload (PyMuPDF)
├── load_dataset.py                 # Reproducible synthetic dataset generator
├── requirements.txt                # Project dependencies
└── README.md                       # Full technical documentation & critical analysis
```

---

## 2. Dataset Sourcing, Labels & Limitations (Requirement 2A)
* **Source & Creation:** Generated reproducibly (`load_dataset.py`) with 2,000 structured Resume–JD pairs spanning five engineering domains (*AI/ML Engineer, Backend Developer, Data Analyst, Frontend Developer, DevOps Engineer*).
* **Ground-Truth Label Logic:**
  * `Suitable` (37.1%): Candidate satisfies all 4 mandatory skills, preferred skills, minimum experience, and required degree level.
  * `Partially Suitable` (33.6%): Candidate meets partial mandatory skills (50%), minor experience shortfall (-1 yr), or omits an education section (25% simulated missing data).
  * `Unsuitable` (29.3%): Candidate originates from an adjacent/unrelated role, lacks required experience/education, or exhibits keyword stuffing (15% injected false-positive keywords).
* **Dataset Limitations & Biases:** Synthetic templates exhibit cleaner formatting and lower lexical variance than real-world PDFs (which often contain multi-column layouts, abbreviations like *"ML"* vs *"Machine Learning"*, and non-standard section headers).

---

## 3. Exploratory Data Analysis — 5 Key Findings (Requirement 2B)
Generated via `python notebooks/eda.py` (charts saved in `notebooks/plots/`):
1. **Balanced Class Distribution:** Classes are well-balanced (`Suitable`: 37.1%, `Partially Suitable`: 33.6%, `Unsuitable`: 29.3%), preventing majority-class bias during training.
2. **Mandatory Skill Overlap Gradient:** Mean mandatory skill match ratio separates classes cleanly (`Suitable`: `1.000`, `Partially Suitable`: `0.500`, `Unsuitable`: `0.079`).
3. **Experience Gap Signal:** Candidate-minus-required experience (`exp_gap`) averages `+1.46 yrs` for `Suitable`, `-0.52 yrs` for `Partially Suitable`, and `-1.91 yrs` for `Unsuitable`.
4. **Missing Education Pattern:** `25.8%` of `Partially Suitable` profiles lack an explicit `Education:` header, proving the need to separate missing information from confirmed degree mismatches.
5. **Keyword Stuffing Anomaly:** `128` `Unsuitable` resumes contain >0 mandatory skill overlap due to injected keywords, confirming that keyword overlap alone cannot classify suitability without experience and semantic context.

---

## 4. Preprocessing & Feature Engineering (Requirement 2C)
* **Data Leakage Prevention:** `train_test_split` (80/20 stratified) is executed *before* fitting `TfidfVectorizer` and `TruncatedSVD` inside `src/train_model.py`.
* **Missing vs. Confirmed Mismatch:** `src/preprocessing.py` sets missing experience or education to `None`, generating explicit binary flags (`exp_missing`, `edu_missing`) rather than falsely penalizing candidates as under-qualified (`edu_mismatch`).
* **Engineered Features (12 total):** `mand_skill_ratio`, `overall_skill_ratio`, `extra_skills_count`, `exp_missing`, `exp_gap`, `exp_ratio`, `edu_missing`, `edu_diff`, `edu_mismatch`, `tfidf_sim` (lexical cosine similarity), `lsa_sim` (TruncatedSVD latent semantic similarity for unseen vocabulary), and `len_ratio`.

---

## 5. Model Comparison & Evaluation (Requirements 2D & 2E)
Evaluated via 5-Fold Stratified Cross-Validation and a 20% holdout test set (`python -m src.train_model`):

| Model | 5-Fold CV Macro F1 | Test Accuracy | Test Macro F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline Logistic Regression (Scaled)** | **0.9974** | **0.9975** | **0.9974** | **1.0000** |
| Random Forest | 0.9930 | 0.9950 | 0.9950 | 1.0000 |
| Gradient Boosting | 0.9942 | 1.0000 | 1.0000 | 1.0000 |
| XGBoost | 0.9916 | 0.9950 | 0.9950 | 1.0000 |

### Error Analysis (5 Real-World & Adversarial Failure Cases)
While holdout test accuracy on clean synthetic data is `1.0000`, stress-testing `predict()` on realistic messy resumes reveals 5 distinct failure modes:
1. **Preferred Skill Count Sensitivity (False Downgrade):** A candidate matching 4/4 mandatory skills and 4+ years experience was scored `57.46` (`Partially Suitable`) because `overall_skill_ratio` dropped when optional/preferred skills were phrased differently. *Fix:* Weight `mand_skill_ratio` higher than `overall_skill_ratio` via domain calibration.
2. **Abbreviation & Synonym Mismatch:** Writing `"ML"` or `"Postgres"` instead of `"Machine Learning"` or `"PostgreSQL"` reduces exact regex overlap. *Fix:* Add a skill canonicalization/alias dictionary in `preprocessing.py`.
3. **Implicit Experience Formats:** Date ranges like `"2021 – Present"` instead of `"4 years"` return `exp_missing = 1`. *Fix:* Add date-range parser (`datetime`) to compute tenure automatically.
4. **Unstructured Multi-Column PDF Text:** PyMuPDF extracts multi-column resumes line-by-line, occasionally splitting `"Skills:"` from its values. *Fix:* Use PyMuPDF block-level sorting (`sort=True`).
5. **Domain-Adjacent Senior Candidates:** A Senior Data Scientist applying for an AI/ML Engineer role with strong Python/SQL/AWS but 2/4 specific frameworks gets penalized on `mand_skill_ratio`. *Fix:* Incorporate pre-trained dense sentence embeddings for semantic skill transferability.

---

## 6. Critical Thinking & Engineering Judgment (Requirement 4)

### A. Skepticism Toward 98%+ Validation Accuracy
A >98% accuracy score on resume screening is a major red flag for **data leakage, synthetic template memorization, or label-rule overfitting**. In our own benchmark, `1.0000` test F1 occurred because the synthetic generator produced deterministic structural boundaries (`mand_skill_ratio` = 1.0 vs 0.5). In production with noisy human resumes, such models degrade sharply due to formatting variance, synonyms, and ambiguous career trajectories.

### B. Root-Cause Diagnosis: High Training Score vs. Poor Real-World Shortlisting
If the model achieves high validation accuracy but poorly ranks real candidates, I would run a systematic 4-step diagnosis:
1. **Distribution Shift Audit:** Compare feature distributions (text length, `exp_missing`, `tfidf_sim`) between training data and live resumes using KL-divergence or KS-tests.
2. **Slice-Based Error Analysis:** Segment errors by job role, seniority, and PDF vs. text input to isolate where extraction fails.
3. **Feature Attribution Check:** Inspect Logistic Regression coefficients / SHAP values to check if spurious features (like `len_ratio`) dominate predictions.
4. **Human-in-the-Loop Disagreement Review:** Audit 50 live recruiter overrides to identify unmodeled domain nuances (e.g., project impact vs. keyword count).

### C. Improving Accuracy Without Collecting More Labeled Data
1. **Skill Ontology & Synonym Normalization:** Map aliases (`k8s` → `kubernetes`, `tf` → `tensorflow`) in preprocessing.
2. **Domain-Specific Data Augmentation:** Perturb existing resumes by dropping headers, shuffling bullet order, and replacing terms with synonyms during training.
3. **Weak Supervision / Heuristic Labeling Functions:** Combine deterministic rules (e.g., hard mandatory-skill thresholds) with model probabilities via confidence calibration.
4. **Hard-Negative Mining:** Synthesize deceptive edge cases (keyword-stuffed resumes with 0 years experience) to sharpen decision boundaries.

### D. Handling Unseen Roles, Skills, and Non-Traditional Profiles
Exact keyword matching fails on novel stacks (e.g., *Rust*, *LangGraph*) or bootcamp/self-taught engineers without formal degrees. Our pipeline mitigates this through:
* **Latent Semantic Analysis (`lsa_sim`)** and n-gram TF-IDF context rather than closed-vocabulary lists alone.
* **Explicit `edu_missing` flags** so self-taught candidates without a listed degree are not automatically labeled `Unsuitable`.
* *Next Upgrade:* Replace SVD with compact pre-trained bi-encoder embeddings (e.g., `all-MiniLM-L6-v2`) to capture semantic similarity across unseen technologies.

### E. Production Monitoring & Drift Detection
Over time, job requirements evolve (e.g., Generative AI skills replacing legacy tools) and candidates optimize resumes for ATS parsers. In production, I would track:
