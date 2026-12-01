import joblib
import numpy as np
from src.preprocessing import parse_resume_and_jd

_MODEL = None
_EXTRACTOR = None
_ENCODER = None

def _load_artifacts():
    global _MODEL, _EXTRACTOR, _ENCODER
    if _MODEL is None:
        _MODEL = joblib.load("models/best_model.joblib")
        _EXTRACTOR = joblib.load("models/feature_extractor.joblib")
        _ENCODER = joblib.load("models/label_encoder.joblib")

def predict(resume: str, job_description: str) -> dict:
    """
    Takes plain-text resume and job_description and returns a JSON-serializable
    dictionary with matching score, suitability, matched/missing skills,
    experience/qualification assessment, and plain-English explanation.
    """
    _load_artifacts()

    parsed = parse_resume_and_jd(resume, job_description)
    features_df = _EXTRACTOR.transform([resume], [job_description])

    probs = _MODEL.predict_proba(features_df).ravel()
    classes = list(_ENCODER.classes_)
    prob_map = {cls: float(p) for cls, p in zip(classes, probs)}

    # Weighted matching score (0-100)
    raw_score = (prob_map.get("Suitable", 0.0) * 100.0) + (prob_map.get("Partially Suitable", 0.0) * 55.0)
    matching_score = round(min(100.0, max(0.0, raw_score)), 2)

    pred_idx = int(np.argmax(probs))
    suitability = str(_ENCODER.inverse_transform([pred_idx]).item())

    # Skill breakdown
    matched_skills = sorted(list(parsed["cand_skills"] & parsed["all_jd_skills"]))
    missing_mandatory = sorted(list(parsed["mandatory_skills"] - parsed["cand_skills"]))

    # Experience & Qualification assessment (distinguishing Missing vs Confirmed Mismatch)
    if parsed["req_exp"] is None:
        exp_status = "No minimum experience specified in JD."
    elif parsed["cand_exp"] is None:
        exp_status = f"Missing Information: Candidate years of experience not detected (JD requires {parsed['req_exp']} yrs)."
    elif parsed["cand_exp"] >= parsed["req_exp"]:
        exp_status = f"Met: Candidate has {parsed['cand_exp']} yrs (JD requires {parsed['req_exp']} yrs)."
    else:
        exp_status = f"Confirmed Mismatch: Candidate has {parsed['cand_exp']} yrs vs {parsed['req_exp']} yrs required."

    if parsed["req_edu"] is None:
        edu_status = "No specific degree requirement detected in JD."
    elif parsed["cand_edu"] is None:
        edu_status = "Missing Information: Education qualification not found in resume."
    elif parsed["cand_edu"] >= parsed["req_edu"]:
        edu_status = "Met: Candidate meets or exceeds required qualification level."
    else:
        edu_status = "Confirmed Mismatch: Candidate qualification level is below JD requirement."

    explanation_parts = [
        f"Classified as '{suitability}' (Score: {matching_score}/100).",
        f"Matched {len(matched_skills)} of {len(parsed['all_jd_skills'])} JD skills."
    ]
    if missing_mandatory:
        explanation_parts.append(f"Missing mandatory skills: {', '.join(missing_mandatory)}.")
    explanation_parts.append(exp_status)
    explanation_parts.append(edu_status)

    return {
        "matching_score": matching_score,
        "suitability": suitability,
        "class_probabilities": {k: round(v, 4) for k, v in prob_map.items()},
        "matched_skills": matched_skills,
        "missing_mandatory_requirements": missing_mandatory,
        "experience_and_qualification_assessment": {
            "experience": exp_status,
            "education": edu_status
        },
        "prediction_explanation": " ".join(explanation_parts)
    }

if __name__ == "__main__":
    sample_res = "Summary: Experienced AI/ML Engineer. Skills: Python, PyTorch, TensorFlow, NLP, Docker. Experience: 4 years. Education: B.Tech in Computer Science"
    sample_jd = "Job Title: AI/ML Engineer\nMandatory Skills: Python, PyTorch, TensorFlow, NLP\nPreferred Skills: Docker, AWS\nMinimum Experience: 3 years\nRequired Qualification: B.Tech in Computer Science"
    import json
    print(json.dumps(predict(sample_res, sample_jd), indent=2))
