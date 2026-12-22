import io
import re
import zipfile
from pypdf import PdfReader


def extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    chunks = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            chunks.append(text)
    return "\n".join(chunks)


def extract_resumes_from_uploads(uploaded_files) -> list[tuple[str, str]]:
    """Returns list of (filename, extracted_text) from PDFs and ZIP archives."""
    results = []
    for uploaded in uploaded_files:
        name = uploaded.name
        data = uploaded.getvalue()
        lower = name.lower()

        if lower.endswith(".pdf"):
            results.append((name, extract_pdf_text(data)))
        elif lower.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for member in zf.infolist():
                    if member.is_dir() or not member.filename.lower().endswith(".pdf"):
                        continue
                    pdf_bytes = zf.read(member.filename)
                    results.append((member.filename, extract_pdf_text(pdf_bytes)))
    return results


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\+\#\.\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
