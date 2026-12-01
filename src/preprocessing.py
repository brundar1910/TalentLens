import re
from datetime import datetime

DEGREE_LEVELS = {
    "high school": 1,
    "diploma": 1,
    "b.sc": 2,
    "bca": 2,
    "b.com": 2,
    "b.tech": 2,
    "b.e": 2,
    "m.sc": 3,
    "mca": 3,
    "m.tech": 3,
    "mba": 3,
    "phd": 4
}

SKILL_ALIASES = {
    "ml": "machine learning",
    "machine-learning": "machine learning",
    "dl": "deep learning",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "sklearn": "scikit-learn",
    "ci cd": "ci/cd",
    "bi": "power bi",
}

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_years_experience(text: str):
    text_low = text.lower()
    matches = re.findall(r"(\d+)\+?\s*(?:years?|yrs?)", text_low)
    if matches:
        return max(int(match) for match in matches)

    date_ranges = re.findall(
        r"(20\d{2}|19\d{2})\s*(?:-|–|—|to)\s*(20\d{2}|19\d{2}|present|current)",
        text_low,
    )
    if date_ranges:
        current_year = datetime.now().year
        durations = []
        for start, end in date_ranges:
            end_year = current_year if end in {"present", "current"} else int(end)
            durations.append(max(0, end_year - int(start)))
        if durations:
            return max(durations)

    return None

def extract_education_level(text: str):
    text_low = text.lower()
    found_levels = [lvl for key, lvl in DEGREE_LEVELS.items() if key in text_low]
    if not found_levels:
        return None  # Missing education info
    return max(found_levels)

def extract_skills_from_text(text: str) -> set:
    # Look for explicit Skills / Mandatory Skills lines first
    skill_lines = re.findall(r"(?:mandatory skills|preferred skills|skills)\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    skills = set()
    if skill_lines:
        for line in skill_lines:
            for item in line.split(","):
                cleaned = item.strip().lower()
                if cleaned:
                    skills.add(SKILL_ALIASES.get(cleaned, cleaned))
    else:
        # Fallback keyword scan for arbitrary plain-text resumes/JDs
        vocab = {
            "python", "pytorch", "tensorflow", "scikit-learn", "machine learning", "nlp", "deep learning",
            "docker", "aws", "mlflow", "sql", "fastapi", "git", "java", "node.js", "rest apis",
            "postgresql", "microservices", "kubernetes", "redis", "ci/cd", "excel", "tableau",
            "power bi", "data visualization", "statistics", "pandas", "numpy", "r", "etl",
            "a/b testing", "bigquery", "javascript", "react", "html", "css", "typescript", "redux",
            "tailwind css", "next.js", "webpack", "figma", "jest", "linux", "terraform", "jenkins",
            "bash", "prometheus", "grafana", "ansible"
        }
        text_low = text.lower()
        for token in vocab:
            if re.search(r"\b" + re.escape(token) + r"\b", text_low):
                skills.add(token)

        for alias, canonical in SKILL_ALIASES.items():
            if re.search(r"\b" + re.escape(alias) + r"\b", text_low):
                skills.add(canonical)
    return skills

def parse_resume_and_jd(resume: str, job_description: str) -> dict:
    # Separate mandatory vs preferred skills in JD if structured
    mand_match = re.search(r"Mandatory Skills\s*:\s*([^\n]+)", job_description, flags=re.IGNORECASE)
    if mand_match:
        mandatory_skills = {s.strip().lower() for s in mand_match.group(1).split(",") if s.strip()}
    else:
        mandatory_skills = extract_skills_from_text(job_description)

    all_jd_skills = extract_skills_from_text(job_description)
    cand_skills = extract_skills_from_text(resume)

    cand_exp = extract_years_experience(resume)
    req_exp = extract_years_experience(job_description)

    cand_edu = extract_education_level(resume)
    req_edu = extract_education_level(job_description)

    return {
        "clean_resume": clean_text(resume),
        "clean_jd": clean_text(job_description),
        "cand_skills": cand_skills,
        "mandatory_skills": mandatory_skills,
        "all_jd_skills": all_jd_skills,
        "cand_exp": cand_exp,
        "req_exp": req_exp,
        "cand_edu": cand_edu,
        "req_edu": req_edu
    }
