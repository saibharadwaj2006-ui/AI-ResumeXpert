"""
Document Ingestion & Resume Validation Module
==============================================
Handles extracting clean text from uploaded `.pdf` and `.docx` resumes
and performing deterministic rule-based verification before scoring or AI calls.
"""

import io
import os
import re
from typing import Optional, Tuple
import pytesseract


INVALID_RESUME_MESSAGE = (
    "The uploaded document does not appear to be a valid resume. "
    "Please upload a properly formatted resume in PDF or DOCX format."
)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


def _read_file_bytes(file_obj) -> bytes:
    """Read bytes safely from a Django UploadedFile, file-like object, or path."""
    if isinstance(file_obj, (str, os.PathLike)):
        with open(file_obj, "rb") as f:
            return f.read()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    content = file_obj.read()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    return content


def extract_text_with_pypdf2(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes using PyPDF2."""
    try:
        import PyPDF2

        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        text_parts = []
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")
        return "\n".join(text_parts)
    except Exception as exc:
        return f"PyPDF2 extraction failed: {exc}"


def extract_text_with_pdfplumber(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes using pdfplumber."""
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            text_parts = []
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")
        return "\n".join(text_parts)
    except Exception as exc:
        return f"pdfplumber extraction failed: {exc}"


def extract_text_with_ocr(pdf_bytes: bytes) -> str:
    """Extract text from image-based PDFs using Tesseract OCR as a fallback."""
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        return "OCR extraction failed: Tesseract not installed."

    try:
        import pdfplumber

        text_parts = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_image = page.to_image(resolution=300).original
                page_text = pytesseract.image_to_string(page_image)
                if page_text and page_text.strip():
                    text_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")
        return "\n".join(text_parts)
    except Exception as exc:
        return f"OCR extraction failed: {exc}"


def extract_text_with_docx(docx_bytes: bytes) -> str:
    """
    Extract text from Microsoft Word (.docx) files across paragraphs and tables.
    Preserves logical reading order and avoids duplicate merged-cell text.
    """
    try:
        import docx

        document = docx.Document(io.BytesIO(docx_bytes))
        blocks = []

        # Extract paragraphs
        for para in document.paragraphs:
            text = para.text.strip()
            if text:
                blocks.append(text)

        # Extract tables (common in two-column or structured Word resumes)
        for table in document.tables:
            seen_cells = set()
            for row in table.rows:
                row_values = []
                for cell in row.cells:
                    cell_id = id(cell._tc)
                    if cell_id in seen_cells:
                        continue
                    seen_cells.add(cell_id)
                    cell_text = "\n".join(
                        p.text.strip() for p in cell.paragraphs if p.text.strip()
                    )
                    if cell_text:
                        row_values.append(cell_text)
                if row_values:
                    blocks.append("\n".join(row_values))

        return "\n".join(blocks)
    except Exception as exc:
        return f"DOCX extraction failed: {exc}"


def clean_extracted_text(raw_text: str) -> str:
    """
    Clean and normalize extracted text while preserving bullet structure
    and line breaks needed for ATS formatting checks and bullet rewrites.
    """
    if not raw_text:
        return ""

    # Remove artificial page markers
    text = re.sub(r"--- Page \d+ ---\n?", "", raw_text)

    # Normalize common Unicode bullets and dashes so bullet detection works cleanly
    bullet_chars = ["•", "●", "◦", "▪", "▫", "‣", "⁃", "∙", "➢", "➤", "✔", "✓", "❖"]
    for b in bullet_chars:
        text = text.replace(b, "- ")

    text = (
        text.replace("–", "-")
        .replace("—", "-")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )

    # Fix hyphenated line-break words: "imple-\nmented" -> "implemented"
    text = re.sub(r"-\n(\w)", r"\1", text)

    # Remove remaining non-printable/non-ASCII symbols
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)

    # Normalize horizontal whitespace per line, preserving newlines
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def validate_is_resume(text: str) -> Tuple[bool, str]:
    """
    Fast, deterministic rule-based verification to ensure the uploaded document
    is actually a resume before running ATS scoring or calling Gemini.

    Checks:
      1. Minimum word count (>= 80 words)
      2. Contact indicator (email, phone, LinkedIn, or GitHub/GitLab URL)
      3. Presence of at least 2 core resume section headers
    """
    if not text or not text.strip():
        return False, INVALID_RESUME_MESSAGE

    words = text.split()
    if len(words) < 80:
        return False, INVALID_RESUME_MESSAGE

    # 1. Contact indicator check
    has_email = bool(re.search(r"\b[\w._%+-]+@[\w.-]+\.[a-z]{2,}\b", text, re.I))
    has_phone = bool(re.search(r"(\+?\d[\d\s\-().]{7,}\d)", text))
    has_profile = bool(
        re.search(r"(linkedin\.com|github\.com|gitlab\.com|portfolio)", text, re.I)
    )
    if not (has_email or has_phone or has_profile):
        return False, INVALID_RESUME_MESSAGE

    # 2. Core resume section header check (require at least 2 distinct sections)
    section_patterns = {
        "education": r"(?:^|\n|\b)(education|academic background|qualifications|university|bachelor|master|b\.?tech|m\.?tech|b\.?sc|m\.?sc)(?:\b|:)",
        "experience": r"(?:^|\n|\b)(work experience|professional experience|experience|employment history|work history|internships?)(?:\b|:)",
        "skills": r"(?:^|\n|\b)(technical skills|core competencies|skills|technologies|tech stack)(?:\b|:)",
        "projects": r"(?:^|\n|\b)(projects|academic projects|personal projects|key projects)(?:\b|:)",
        "summary": r"(?:^|\n|\b)(professional summary|summary|career objective|objective|profile)(?:\b|:)",
        "certifications": r"(?:^|\n|\b)(certifications|certificates|licenses|achievements|awards)(?:\b|:)",
    }

    text_lower = text.lower()
    matched_sections = sum(
        1 for pattern in section_patterns.values() if re.search(pattern, text_lower)
    )

    if matched_sections < 2:
        return False, INVALID_RESUME_MESSAGE

    return True, "Valid resume detected."


def extract_resume_text(uploaded_file, filename: Optional[str] = None) -> dict:
    """
    Main document extraction entrypoint supporting both `.pdf` and `.docx`.
    """
    name = filename or getattr(uploaded_file, "name", "") or ""
    ext = os.path.splitext(name.lower())[1]

    if ext not in ALLOWED_EXTENSIONS:
        return {
            "text": "",
            "method": "none",
            "char_count": 0,
            "success": False,
            "error": "Unsupported file format. Only PDF and DOCX files are accepted.",
        }

    try:
        file_bytes = _read_file_bytes(uploaded_file)
    except Exception as exc:
        return {
            "text": "",
            "method": "none",
            "char_count": 0,
            "success": False,
            "error": f"Failed to read uploaded file: {exc}",
        }

    if ext == ".docx":
        raw_docx = extract_text_with_docx(file_bytes)
        if raw_docx.startswith("DOCX extraction failed"):
            return {
                "text": "",
                "method": "docx",
                "char_count": 0,
                "success": False,
                "error": raw_docx,
            }
        cleaned = clean_extracted_text(raw_docx)
        return {
            "text": cleaned,
            "method": "python-docx",
            "char_count": len(cleaned),
            "success": len(cleaned) > 0,
        }

    # PDF path: try pdfplumber and PyPDF2 first, only run OCR if insufficient text
    results = {}

    plumber_raw = extract_text_with_pdfplumber(file_bytes)
    if not plumber_raw.startswith("pdfplumber extraction failed"):
        results["pdfplumber"] = clean_extracted_text(plumber_raw)

    pypdf2_raw = extract_text_with_pypdf2(file_bytes)
    if not pypdf2_raw.startswith("PyPDF2 extraction failed"):
        results["pypdf2"] = clean_extracted_text(pypdf2_raw)

    best_so_far = max((len(v) for v in results.values()), default=0)
    if best_so_far < 100:
        ocr_raw = extract_text_with_ocr(file_bytes)
        if not ocr_raw.startswith("OCR extraction failed"):
            results["ocr"] = clean_extracted_text(ocr_raw)

    if not results:
        return {
            "text": "",
            "method": "none",
            "char_count": 0,
            "success": False,
            "error": "All PDF extraction methods failed.",
        }

    best_method = None
    best_text = ""
    for method in ["pdfplumber", "pypdf2", "ocr"]:
        if method in results and len(results[method]) > len(best_text):
            best_text = results[method]
            best_method = method

    return {
        "text": best_text,
        "method": best_method or "none",
        "char_count": len(best_text),
        "success": len(best_text) > 0,
    }
