import os
import re
import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix
from src.predict import predict

st.set_page_config(page_title="TalentMatch AI", page_icon="🎯", layout="wide")

st.markdown("""
<style>
    .block-container { padding-top: 2.2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4338ca 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(49, 46, 129, 0.25);
    }
    .hero-banner h1 { margin: 0; font-size: 1.85rem; font-weight: 700; color: #ffffff; }
    .hero-banner p { margin: 0.4rem 0 0 0; color: #c7d2fe; font-size: 0.98rem; }
    .kpi-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    .kpi-title { font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-value { font-size: 1.75rem; font-weight: 800; margin-top: 0.2rem; }
    .pill-match {
        display: inline-block; background: #dcfce7; color: #166534;
        padding: 4px 12px; border-radius: 999px; font-size: 0.85rem; font-weight: 600; margin: 3px;
    }
    .pill-miss {
        display: inline-block; background: #fee2e2; color: #991b1b;
        padding: 4px 12px; border-radius: 999px; font-size: 0.85rem; font-weight: 600; margin: 3px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <h1>🎯 TalentMatch AI — Executive Talent Intelligence</h1>
    <p>Hybrid ML screening combining skill canonicalization, date-range tenure parsing, and latent semantic matching.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Screening Controls")
    shortlist_threshold = st.slider("Auto-Shortlist Score Threshold", 50, 95, 75, step=5)
    st.caption("Candidates scoring above this threshold are flagged for fast-track interviews.")
    st.divider()
    st.markdown("**Active Pipeline Components:**")
    st.markdown("✅ Skill Alias Canonicalizer\n\n✅ Date-Span Tenure Extractor\n\n✅ Calibrated ML Classifier\n\n✅ Missing vs. Mismatch Detector")

SAMPLES = {
    "Custom Input": ("", ""),
    "🟢 Strong Match (AI/ML Engineer)": (
        "Summary: Seasoned AI/ML Engineer delivering production NLP and Deep Learning models.\nSkills: Python, PyTorch, TensorFlow, ML, Docker, AWS\nWork History: ML Engineer (2021 - 2026)\nEducation: M.Tech in AI",
        "Job Title: AI/ML Engineer\nMandatory Skills: Python, PyTorch, TensorFlow, Machine Learning\nPreferred Skills: Docker, AWS\nMinimum Experience: 3 years\nRequired Qualification: B.Tech in Computer Science"
    ),
    "🔴 Keyword-Stuffed Trap (Unsuitable)": (
        "Summary: Frontend Designer exploring AI roles.\nSkills: HTML, CSS, Figma, Python, PyTorch\nExperience: 1 years\nEducation: High School Diploma",
        "Job Title: AI/ML Engineer\nMandatory Skills: Python, PyTorch, TensorFlow, NLP\nPreferred Skills: Docker, AWS\nMinimum Experience: 4 years\nRequired Qualification: B.Tech in Computer Science"
    ),
    "🟡 Missing Education Info (Partially Suitable)": (
        "Summary: Backend Developer experienced with APIs and cloud databases.\nSkills: Python, SQL, REST APIs, Postgres, Git\nExperience: 2 years",
        "Job Title: Backend Developer\nMandatory Skills: Python, Java, SQL, REST APIs\nPreferred Skills: PostgreSQL, Docker\nMinimum Experience: 2 years\nRequired Qualification: B.Tech in Computer Science"
    )
}

def extract_text_from_pdf(uploaded_file) -> str:
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    return "\n".join(
        page.get_text("text", sort=True)
        for page in doc
    )

tab_screen, tab_models, tab_eda = st.tabs([
    "🔍 Candidate Screening",
    "📊 Model Benchmarks & Feature Importance",
    "📈 Dataset EDA Insights"
])

# ---------------- TAB 1: CANDIDATE SCREENING ----------------
with tab_screen:
    selected_preset = st.selectbox("⚡ Quick-Load Demo Profile:", list(SAMPLES.keys()))
    default_res, default_jd = SAMPLES[selected_preset]
    st.caption("Enter or upload a candidate to generate an input-specific screening result.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📄 Candidate Resume")
        input_mode = st.radio("Source:", ["Paste Text", "Upload PDF"], horizontal=True)
        resume_text = ""
        if input_mode == "Paste Text":
            resume_text = st.text_area("Resume Content", value=default_res, height=220, placeholder="Paste candidate resume...")
        else:
            pdf_file = st.file_uploader("Upload Resume PDF", type=["pdf"])
            if pdf_file is not None:
                resume_text = extract_text_from_pdf(pdf_file)
                st.success("PDF extracted successfully!")
                with st.expander("Preview Extracted Text"):
                    st.write(resume_text)

    with col2:
        st.subheader("💼 Job Description")
        jd_input_mode = st.radio(
            "Job Description Source:",
            ["Paste Text", "Upload PDF"],
            horizontal=True,
            key="jd_source"
        )
        jd_text = ""
        if jd_input_mode == "Paste Text":
            jd_text = st.text_area(
                "Job Requirements",
                value=default_jd,
                height=265,
                placeholder="Paste target job description..."
            )
        else:
            jd_pdf_file = st.file_uploader(
                "Upload Job Description PDF",
                type=["pdf"],
                key="jd_pdf"
            )
            if jd_pdf_file is not None:
                jd_text = extract_text_from_pdf(jd_pdf_file)
                st.success("Job Description PDF extracted successfully!")
                with st.expander("Preview Extracted JD Text"):
                    st.write(jd_text)

    if st.button("🚀 Run AI Suitability Analysis", type="primary"):
        if not resume_text.strip() or not jd_text.strip():
            st.warning("Please enter both a Resume and a Job Description.")
        else:
            result = predict(resume_text, jd_text)
            score = result["matching_score"]
            verdict = result["suitability"]

            verdict_color = "#16a34a" if verdict == "Suitable" else ("#d97706" if verdict == "Partially Suitable" else "#dc2626")
            if verdict == "Suitable" and score >= shortlist_threshold:
                action_badge = "FAST-TRACK INTERVIEW"
                action_note = "The profile meets the model verdict and configured shortlist threshold."
            elif verdict == "Suitable":
                action_badge = "MANUAL REVIEW"
                action_note = "The class is Suitable, but the calibrated score is below the configured threshold."
            else:
                action_badge = "MANUAL REVIEW / HOLD"
                action_note = "The model did not classify this profile as Suitable."

            st.divider()
            k1, k2, k3 = st.columns(3)
            with k1:
                st.markdown(f'<div class="kpi-card"><div class="kpi-title">Calibrated Match Score</div><div class="kpi-value" style="color:{verdict_color};">{score} / 100</div></div>', unsafe_allow_html=True)
            with k2:
                st.markdown(f'<div class="kpi-card"><div class="kpi-title">AI Suitability Verdict</div><div class="kpi-value" style="color:{verdict_color};">{verdict}</div></div>', unsafe_allow_html=True)
            with k3:
                st.markdown(f'<div class="kpi-card"><div class="kpi-title">Recommended Action</div><div class="kpi-value" style="font-size:1.3rem; color:#1e293b;">{action_badge}</div></div>', unsafe_allow_html=True)

            st.progress(int(score))
            st.info(f"**AI Rationale:** {result['prediction_explanation']}")

            c_left, c_right = st.columns((1.2, 1))
            with c_left:
                st.markdown("#### ✅ Matched Skills")
                if result["matched_skills"]:
                    pills = "".join(f'<span class="pill-match">{s}</span>' for s in result["matched_skills"])
                    st.markdown(pills, unsafe_allow_html=True)
                else:
                    st.write("No matching JD skills detected.")

                st.markdown("#### ❌ Missing Mandatory Requirements")
                if result["missing_mandatory_requirements"]:
                    miss_pills = "".join(f'<span class="pill-miss">{s}</span>' for s in result["missing_mandatory_requirements"])
                    st.markdown(miss_pills, unsafe_allow_html=True)
                else:
                    st.success("All mandatory skills satisfied!")

                st.markdown("#### 📋 Experience & Qualification Audit")
                st.write("• **Experience:**", result["experience_and_qualification_assessment"]["experience"])
                st.write("• **Education:**", result["experience_and_qualification_assessment"]["education"])

            with c_right:
                st.markdown("#### 📊 Class Probability Distribution")
                prob_df = pd.DataFrame({
                    "Class": list(result["class_probabilities"].keys()),
                    "Probability": list(result["class_probabilities"].values())
                }).set_index("Class")
                st.bar_chart(prob_df, height=260)
                st.caption(action_note)
                st.caption("This system supports screening decisions; it does not replace human recruiter review.")

            with st.expander("🧾 View Raw JSON Payload (API Response)"):
                st.json(result)

# ---------------- TAB 2: MODEL BENCHMARKS & INTERPRETABILITY ----------------
with tab_models:
    st.subheader("🏆 4-Model Cross-Validation & Holdout Benchmark")
    st.caption("Project-wide evaluation: these results do not change with each candidate.")
    if os.path.exists("models/model_comparison.csv"):
        comp_df = pd.read_csv("models/model_comparison.csv")
        st.dataframe(comp_df, hide_index=True)

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("#### Macro F1 & Accuracy Comparison")
            chart_df = comp_df.set_index("Model")[["CV_Macro_F1", "Test_Macro_F1", "Test_Accuracy"]]
            st.bar_chart(chart_df, height=300)
        with m_col2:
            st.markdown("#### Holdout Confusion Matrix (Counts)")
            if os.path.exists("models/test_predictions.csv"):
                preds_df = pd.read_csv("models/test_predictions.csv")
                labels = ["Suitable", "Partially Suitable", "Unsuitable"]
                cm = confusion_matrix(preds_df["y_true"], preds_df["y_pred"], labels=labels)
                cm_df = pd.DataFrame(cm, index=[f"Actual: {l}" for l in labels], columns=[f"Pred: {l}" for l in labels])
                st.dataframe(cm_df)
                acc_pct = (preds_df["y_true"] == preds_df["y_pred"]).mean() * 100
                st.metric("Holdout Test Accuracy", f"{acc_pct:.2f}%", f"{len(preds_df)} evaluated pairs")

    if os.path.exists("models/feature_importance.csv"):
        st.markdown("#### 🔍 Feature Importance (What Drives Predictions?)")
        fi_df = pd.read_csv("models/feature_importance.csv").set_index("Feature")
        st.bar_chart(fi_df, height=300)

# ---------------- TAB 3: DATASET EDA INSIGHTS ----------------
with tab_eda:
    dataset_path = "dataset/synthetic_dataset.csv"
    if os.path.exists(dataset_path):
        eda_df = pd.read_csv(dataset_path)
        st.subheader(f"📈 Project Dataset EDA ({len(eda_df):,} Synthetic Resume–JD Pairs)")
        st.caption("Static analysis of the project dataset; these insights do not change with candidate input.")
        st.warning(
            "A reproducible synthetic dataset provides a controlled environment for evaluating the complete pipeline. "
            "The next production step is validation with diverse, consented, real-world resume and recruiter-labeled data."
        )

        label_counts = eda_df["label"].value_counts()
        k1, k2, k3 = st.columns(3)
        k1.metric("Suitable", int(label_counts.get("Suitable", 0)))
        k2.metric("Partially Suitable", int(label_counts.get("Partially Suitable", 0)))
        k3.metric("Unsuitable", int(label_counts.get("Unsuitable", 0)))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Label Distribution")
            plot_path = "notebooks/plots/1_label_distribution.png"
            if os.path.exists(plot_path):
                st.image(plot_path, use_container_width=True)
        with c2:
            st.markdown("#### Mandatory Skill Match Ratio")
            plot_path = "notebooks/plots/2_skill_ratio_boxplot.png"
            if os.path.exists(plot_path):
                st.image(plot_path, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("#### Experience Gap")
            plot_path = "notebooks/plots/3_experience_gap.png"
            if os.path.exists(plot_path):
                st.image(plot_path, use_container_width=True)
        with c4:
            st.markdown("#### Suitability by Job Category")
            plot_path = "notebooks/plots/4_category_breakdown.png"
            if os.path.exists(plot_path):
                st.image(plot_path, use_container_width=True)

        st.markdown("#### Key EDA Findings")
        st.markdown(
            """
            - Classes are well balanced, reducing majority-class bias.
            - Suitable candidates have much higher mandatory-skill overlap.
            - Experience shortfalls become more pronounced for partially suitable and unsuitable candidates.
            - Suitability patterns vary across the five job categories.
            """
        )
    else:
        st.error("Dataset not found: `dataset/synthetic_dataset.csv`")
