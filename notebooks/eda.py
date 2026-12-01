import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("notebooks/plots", exist_ok=True)
df = pd.read_csv("dataset/synthetic_dataset.csv")

df["resume_word_count"] = df["resume_text"].apply(lambda x: len(x.split()))
df["has_education"] = df["resume_text"].apply(lambda x: "Education:" in x)
df["cand_exp"] = df["resume_text"].apply(lambda x: int(re.search(r"Experience:\s*(\d+)", x).group(1)))
df["req_exp"] = df["job_description"].apply(lambda x: int(re.search(r"Minimum Experience:\s*(\d+)", x).group(1)))
df["exp_gap"] = df["cand_exp"] - df["req_exp"]

def skill_overlap(row):
    r_skills = set(re.search(r"Skills:\s*(.*)", row["resume_text"]).group(1).lower().split(", "))
    m_skills = set(re.search(r"Mandatory Skills:\s*(.*)", row["job_description"]).group(1).lower().split(", "))
    return len(r_skills & m_skills) / len(m_skills)

df["mandatory_skill_ratio"] = df.apply(skill_overlap, axis=1)

print("=== 5 KEY EDA FINDINGS ===")
print("1. Class Balance:\n", df["label"].value_counts(normalize=True).round(3))
print("\n2. Mean Mandatory Skill Overlap by Suitability:\n", df.groupby("label")["mandatory_skill_ratio"].mean().round(3))
print("\n3. Mean Experience Gap (Candidate - Required) by Suitability:\n", df.groupby("label")["exp_gap"].mean().round(2))
print("\n4. Missing Education Section Rate by Suitability:\n", (1 - df.groupby("label")["has_education"].mean()).round(3))
print("\n5. Keyword Stuffing Anomaly (Unsuitable candidates with >0 skill overlap):",
      len(df[(df["label"] == "Unsuitable") & (df["mandatory_skill_ratio"] > 0)]))

order = ("Suitable", "Partially Suitable", "Unsuitable")

plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="label", order=order)
plt.title("Finding 1: Suitability Label Distribution")
plt.savefig("notebooks/plots/1_label_distribution.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="label", y="mandatory_skill_ratio", order=order)
plt.title("Finding 2: Mandatory Skill Match Ratio vs Suitability")
plt.savefig("notebooks/plots/2_skill_ratio_boxplot.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="label", y="exp_gap", order=order)
plt.title("Finding 3: Experience Gap (Years) Across Suitability Classes")
plt.savefig("notebooks/plots/3_experience_gap.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(8, 4))
sns.countplot(data=df, x="job_category", hue="label")
plt.xticks(rotation=20)
plt.title("Finding 4: Suitability Distribution Across Job Categories")
plt.savefig("notebooks/plots/4_category_breakdown.png", bbox_inches="tight")
plt.close()

print("\nAll 4 EDA charts saved in 'notebooks/plots/'!")
