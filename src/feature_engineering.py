import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing import parse_resume_and_jd

class ResumeJDFeatureExtractor:
    def __init__(self, n_components=30):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, stop_words="english")
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.is_fitted = False

    def fit(self, resumes, jds):
        corpus = list(resumes) + list(jds)
        tfidf_matrix = self.tfidf.fit_transform(corpus)
        n_comp = min(self.svd.n_components, tfidf_matrix.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max(2, n_comp), random_state=42)
        self.svd.fit(tfidf_matrix)
        self.is_fitted = True
        return self

    def transform(self, resumes, jds) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Feature extractor must be fitted on training data first (prevents data leakage).")

        rows = []
        for res, jd in zip(resumes, jds):
            parsed = parse_resume_and_jd(res, jd)

            # 1. Skill overlap features
            mand = parsed["mandatory_skills"]
            all_jd = parsed["all_jd_skills"]
            cand = parsed["cand_skills"]

            mand_ratio = len(cand & mand) / len(mand) if mand else 0.0
            overall_skill_ratio = len(cand & all_jd) / len(all_jd) if all_jd else 0.0
            extra_skills_count = len(cand - all_jd)

            # 2. Experience features & missing flags
            exp_missing = 1 if (parsed["cand_exp"] is None or parsed["req_exp"] is None) else 0
            if exp_missing:
                exp_gap = 0.0
                exp_ratio = 1.0
            else:
                exp_gap = float(parsed["cand_exp"] - parsed["req_exp"])
                exp_ratio = float(parsed["cand_exp"]) / max(1.0, float(parsed["req_exp"]))

            # 3. Education features & missing vs confirmed mismatch flags
            edu_missing = 1 if (parsed["cand_edu"] is None or parsed["req_edu"] is None) else 0
            if edu_missing:
                edu_diff = 0.0
                edu_mismatch = 0
            else:
                edu_diff = float(parsed["cand_edu"] - parsed["req_edu"])
                edu_mismatch = 1 if parsed["cand_edu"] < parsed["req_edu"] else 0

            # 4. Lexical (TF-IDF) & Latent Semantic (SVD) cosine similarities for unseen vocabulary
            vec_res = self.tfidf.transform([parsed["clean_resume"]])
            vec_jd = self.tfidf.transform([parsed["clean_jd"]])
            tfidf_sim = float(cosine_similarity(vec_res, vec_jd).item())

            lsa_res = self.svd.transform(vec_res)
            lsa_jd = self.svd.transform(vec_jd)
            lsa_sim = float(cosine_similarity(lsa_res, lsa_jd).item())

            # 5. Length ratio (guards against keyword stuffing / sparse profiles)
            len_ratio = len(parsed["clean_resume"].split()) / max(1, len(parsed["clean_jd"].split()))

            rows.append({
                "mand_skill_ratio": mand_ratio,
                "overall_skill_ratio": overall_skill_ratio,
                "extra_skills_count": extra_skills_count,
                "exp_missing": exp_missing,
                "exp_gap": exp_gap,
                "exp_ratio": exp_ratio,
                "edu_missing": edu_missing,
                "edu_diff": edu_diff,
                "edu_mismatch": edu_mismatch,
                "tfidf_sim": tfidf_sim,
                "lsa_sim": lsa_sim,
                "len_ratio": len_ratio
            })

        return pd.DataFrame(rows)
