import pandas as pd
import streamlit as st

from parser import extract_resumes_from_uploads, normalize_text
from scorer import build_upgrade_actions, score_candidates

st.set_page_config(page_title="Batch Resume Ranker & Upgrader", layout="wide")
st.title("JD-to-Candidate Screening Copilot")
st.caption("Batch-rank resumes for recruiters, or diagnose and upgrade a single resume against a JD.")

mode = st.radio("Workflow", ["Recruiter Batch Ranker", "Candidate Upgrade Mode"], horizontal=True)

with st.sidebar:
    st.header("Scoring Weights")
    tfidf_w = st.slider("TF-IDF Similarity", 0.0, 1.0, 0.55, 0.05)
    skill_w = st.slider("Skill Coverage", 0.0, 1.0, 0.45, 0.05)
    min_score = st.slider("Minimum Score Filter (%)", 0, 100, 0, 5)
    custom_vocab_raw = st.text_area(
        "Custom Skills (optional, comma-separated)",
        placeholder="e.g. rag, LangChain, Snowflake, ATS, Boolean",
    )

jd_text = st.text_area("Job Description", height=180, placeholder="Paste the target job description here...")
uploaded_files = st.file_uploader(
    "Upload Resumes (PDF or ZIP)",
    type=["pdf", "zip"],
    accept_multiple_files=True,
)

if st.button("Analyze", type="primary"):
    if not jd_text.strip() or not uploaded_files:
        st.warning("Provide both a Job Description and at least one PDF/ZIP resume.")
        st.stop()

    extracted = extract_resumes_from_uploads(uploaded_files)
    cleaned_candidates = [(name, normalize_text(text)) for name, text in extracted if text.strip()]

    if not cleaned_candidates:
        st.error("Could not extract readable text from the uploaded files.")
        st.stop()

    custom_skills = [s.strip().lower() for s in custom_vocab_raw.split(",") if s.strip()] or None
    results = score_candidates(
        jd_clean=normalize_text(jd_text),
        candidates=cleaned_candidates,
        tfidf_weight=tfidf_w,
        skill_weight=skill_w,
        custom_skills=custom_skills,
    )
    filtered = [r for r in results if r["match_score"] >= min_score]

    if mode == "Recruiter Batch Ranker":
        df = pd.DataFrame([
            {k: v for k, v in r.items() if k != "missing_list"}
            for r in filtered
        ])
        st.subheader(f"Ranked Shortlist ({len(df)} candidates)")
        st.dataframe(df, use_container_width=True)

        if not df.empty:
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download Shortlist CSV", csv_bytes, "shortlist.csv", "text/csv")
    else:
        top = filtered[0] if filtered else results[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Overall Match", f"{top['match_score']}%")
        c2.metric("TF-IDF Similarity", f"{top['tfidf_score']}%")
        c3.metric("Skill Coverage", f"{top['skill_coverage']}%")

        st.subheader(f"Upgrade Plan for {top['candidate']}")
        st.write("**Matched Skills:**", top["matched_skills"])
        st.write("**Missing Skills:**", top["missing_skills"])
        for tip in build_upgrade_actions(top["missing_list"], top["char_count"]):
            st.markdown(f"- {tip}")
