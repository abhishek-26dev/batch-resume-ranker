import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_SKILLS = [
    "python", "java", "sql", "javascript", "typescript", "react", "fastapi", "django",
    "flask", "docker", "kubernetes", "aws", "gcp", "azure", "git", "linux",
    "machine learning", "deep learning", "nlp", "scikit-learn", "pandas", "numpy",
    "pytorch", "tensorflow", "llm", "rag", "streamlit", "power bi", "tableau", "spark",
    "airflow", "rest api", "microservices", "ci/cd", "ats", "boolean search",
]


def extract_skills(text: str, skill_vocab: list[str] | None = None) -> set[str]:
    vocab = skill_vocab or DEFAULT_SKILLS
    found = set()
    for skill in vocab:
        pattern = r"(?<!\w)" + re.escape(skill.lower()) + r"(?!\w)"
        if re.search(pattern, text):
            found.add(skill)
    return found


def score_candidates(
    jd_clean: str,
    candidates: list[tuple[str, str]],
    tfidf_weight: float = 0.55,
    skill_weight: float = 0.45,
    custom_skills: list[str] | None = None,
) -> list[dict]:
    if not candidates:
        return []

    vocab = custom_skills if custom_skills else DEFAULT_SKILLS
    jd_skills = extract_skills(jd_clean, vocab)

    corpus = [jd_clean] + [c_clean for _, c_clean in candidates]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    jd_vec = matrix[0:1]
    cand_vecs = matrix[1:]
    sim_scores = cosine_similarity(jd_vec, cand_vecs).flatten()

    rows = []
    for idx, (filename, raw_text) in enumerate(candidates):
        clean = corpus[idx + 1]
        cand_skills = extract_skills(clean, vocab)

        if jd_skills:
            matched = sorted(jd_skills & cand_skills)
            missing = sorted(jd_skills - cand_skills)
            skill_ratio = len(matched) / len(jd_skills)
        else:
            matched = []
            missing = []
            skill_ratio = float(sim_scores[idx])

        tfidf_pct = float(sim_scores[idx]) * 100.0
        skill_pct = skill_ratio * 100.0
        total_weight = max(tfidf_weight + skill_weight, 1e-6)
        final_score = ((tfidf_pct * tfidf_weight) + (skill_pct * skill_weight)) / total_weight

        rows.append({
            "candidate": filename,
            "match_score": round(final_score, 1),
            "tfidf_score": round(tfidf_pct, 1),
            "skill_coverage": round(skill_pct, 1),
            "matched_skills": ", ".join(matched) if matched else "-",
            "missing_skills": ", ".join(missing) if missing else "None",
            "missing_list": missing,
            "char_count": len(raw_text),
        })

    rows.sort(key=lambda r: r["match_score"], reverse=True)
    return rows


def build_upgrade_actions(missing_skills: list[str], char_count: int) -> list[str]:
    actions = []
    if char_count < 900:
        actions.append("Resume text looks short after PDF parsing—verify it isn't a scanned image and add measurable impact bullets.")

    for skill in missing_skills[:6]:
        actions.append(
            f"If you have hands-on work with **{skill}**, add a concrete bullet showing *action + tool + outcome* (e.g., metrics, latency, volume, or time saved)."
        )

    if not actions:
        actions.append("Strong keyword alignment—focus on quantifying outcomes and tailoring your top summary line to the role.")
    return actions
