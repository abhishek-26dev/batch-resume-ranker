
# JD-to-Candidate Screening Copilot

A local Streamlit tool for **batch resume ranking** (recruiters) and **targeted resume upgrades** (candidates) using hybrid TF-IDF cosine similarity and skill-gap analysis.

## Features
- **Recruiter Batch Ranker:** Upload multiple PDFs or a ZIP archive, filter by minimum match score, and export a shortlist CSV.
- **Candidate Upgrade Mode:** Diagnose missing skills against a JD and generate concrete bullet-upgrade prompts.
- **Configurable Scoring:** Adjust TF-IDF vs. skill-coverage weights and supply custom role keywords.
- **Privacy-First:** Runs locally with no external resume storage.

## Project Structure
- `app.py` — Streamlit UI and workflow modes
- `scorer.py` — Hybrid similarity, skill extraction, and upgrade recommendations
- `parser.py` — PDF/ZIP text extraction and normalization
- `requirements.txt` — Python dependencies

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
