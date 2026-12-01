import os
import random
import pandas as pd

random.seed(42)

ROLES = {
    "AI/ML Engineer": {
        "core_skills": ["Python", "PyTorch", "TensorFlow", "Scikit-learn", "Machine Learning", "NLP", "Deep Learning"],
        "bonus_skills": ["Docker", "AWS", "MLflow", "SQL", "FastAPI", "Git"],
        "edu": ["B.Tech in Computer Science", "M.Tech in AI", "B.E. in Information Technology", "M.Sc. in Data Science"]
    },
    "Backend Developer": {
        "core_skills": ["Python", "Java", "Node.js", "SQL", "REST APIs", "PostgreSQL", "Microservices"],
        "bonus_skills": ["Docker", "Kubernetes", "Redis", "AWS", "Git", "CI/CD"],
        "edu": ["B.Tech in Computer Science", "BCA", "MCA", "B.E. in Software Engineering"]
    },
    "Data Analyst": {
        "core_skills": ["SQL", "Python", "Excel", "Tableau", "Power BI", "Data Visualization", "Statistics"],
        "bonus_skills": ["Pandas", "NumPy", "R", "ETL", "A/B Testing", "BigQuery"],
        "edu": ["B.Sc. in Statistics", "B.Com", "B.Tech in Computer Science", "MBA in Business Analytics"]
    },
    "Frontend Developer": {
        "core_skills": ["JavaScript", "React", "HTML", "CSS", "TypeScript", "Redux", "Tailwind CSS"],
        "bonus_skills": ["Next.js", "Git", "Webpack", "REST APIs", "Figma", "Jest"],
        "edu": ["B.Tech in Information Technology", "BCA", "B.Sc. in Computer Science", "B.E. in Computer Engineering"]
    },
    "DevOps Engineer": {
        "core_skills": ["AWS", "Docker", "Kubernetes", "Linux", "CI/CD", "Terraform", "Jenkins"],
        "bonus_skills": ["Python", "Bash", "Prometheus", "Grafana", "Ansible", "Git"],
        "edu": ["B.Tech in Computer Science", "B.E. in Electronics", "MCA", "B.Sc. in IT"]
    }
}

ALIASES = {
    "Machine Learning": ("Machine Learning", "ML"),
    "Deep Learning": ("Deep Learning", "DL"),
    "PostgreSQL": ("PostgreSQL", "Postgres"),
    "Kubernetes": ("Kubernetes", "K8s"),
    "JavaScript": ("JavaScript", "JS"),
    "TypeScript": ("TypeScript", "TS"),
    "Scikit-learn": ("Scikit-learn", "sklearn")
}

def apply_noise(skill: str) -> str:
    if skill in ALIASES and random.random() < 0.35:
        return random.choice(ALIASES[skill])
    return skill

def format_experience(years: int) -> str:
    if random.random() < 0.35 and years > 0:
        start_yr = 2026 - years
        return f"Work History: Software Engineer ({start_yr} - 2026)"
    return f"Experience: {years} years of professional experience."

def generate_pair():
    jd_role = random.choice(list(ROLES.keys()))
    jd_info = ROLES[jd_role]

    req_skills = random.sample(jd_info["core_skills"], 4) + random.sample(jd_info["bonus_skills"], 2)
    req_exp = random.choice((1, 2, 3, 4, 5))
    req_edu = random.choice(jd_info["edu"])

    jd_text = (
        f"Job Title: {jd_role}\n"
        f"Mandatory Skills: {', '.join(req_skills[:4])}\n"
        f"Preferred Skills: {', '.join(req_skills[4:])}\n"
        f"Minimum Experience: {req_exp} years\n"
        f"Required Qualification: {req_edu} or equivalent."
    )

    suitability = random.choices(
        ("Suitable", "Partially Suitable", "Unsuitable"),
        weights=(0.35, 0.35, 0.30),
        k=1
    ).pop()

    if suitability == "Suitable":
        raw_skills = req_skills[:4] + random.sample(jd_info["bonus_skills"], 2)
        cand_exp = req_exp + random.randint(0, 3)
        cand_edu = req_edu
        summary = f"Seasoned {jd_role} delivering production systems using {', '.join(raw_skills[:3])}."
    elif suitability == "Partially Suitable":
        raw_skills = random.sample(req_skills[:4], 2) + random.sample(jd_info["bonus_skills"], 2)
        cand_exp = max(0, req_exp - random.randint(0, 1))
        cand_edu = "" if random.random() < 0.25 else random.choice(jd_info["edu"])
        summary = f"Developer transitioning into {jd_role} with hands-on work in {', '.join(raw_skills[:2])}."
    else:
        other_roles = [r for r in ROLES.keys() if r != jd_role]
        wrong_role = random.choice(other_roles)
        wrong_info = ROLES[wrong_role]
        raw_skills = random.sample(wrong_info["core_skills"], 4)
        if random.random() < 0.20:
            raw_skills.extend(random.sample(req_skills[:4], 2))
        cand_exp = random.randint(0, 2)
        cand_edu = "High School Diploma" if random.random() < 0.3 else random.choice(wrong_info["edu"])
        summary = f"{wrong_role} exploring new opportunities, background in {', '.join(raw_skills[:3])}."

    noisy_skills = [apply_noise(s) for s in raw_skills]
    edu_line = f"Education: {cand_edu}\n" if cand_edu else ""

    if random.random() < 0.15:
        resume_text = f"{summary} Proficient in {', '.join(noisy_skills)}. {format_experience(cand_exp)} {edu_line}"
    else:
        resume_text = (
            f"Summary: {summary}\n"
            f"Skills: {', '.join(noisy_skills)}\n"
            f"{format_experience(cand_exp)}\n"
            f"{edu_line}"
        )

    return {
        "resume_text": resume_text.strip(),
        "job_description": jd_text.strip(),
        "job_category": jd_role,
        "label": suitability
    }

def main():
    os.makedirs("dataset", exist_ok=True)
    df = pd.DataFrame([generate_pair() for _ in range(2000)])
    df.to_csv("dataset/synthetic_dataset.csv", index=False)
    print("Generated 2,000 realistic noisy Resume-JD pairs in 'dataset/synthetic_dataset.csv'!")
    print(df["label"].value_counts())

if __name__ == "__main__":
    main()
