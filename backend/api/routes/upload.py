"""
backend/api/routes/upload.py
File upload with text extraction (txt, pdf, docx).
"""

import io
import logging

from fastapi import APIRouter, Depends, File, UploadFile

from backend.api.deps import rate_limited_user

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10MB
MAX_PDF_PAGES = 50
MAX_EXTRACTED_CHARS = 20000


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    user_id: str = Depends(rate_limited_user),
):
    if not file.filename:
        return {"error": "No file provided"}

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        return {"error": "File too large (max 10MB)"}

    filename = file.filename.lower()
    extracted_text = ""

    try:
        if filename.endswith(".txt"):
            extracted_text = content.decode("utf-8", errors="replace")

        elif filename.endswith(".pdf"):
            import pdfplumber

            with pdfplumber.open(io.BytesIO(content)) as pdf:
                pages_text = []
                for page in pdf.pages[:MAX_PDF_PAGES]:
                    text = page.extract_text()
                    if text:
                        pages_text.append(text)
                extracted_text = "\n\n".join(pages_text)

        elif filename.endswith(".docx"):
            from docx import Document

            doc = Document(io.BytesIO(content))
            extracted_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())

        else:
            return {"error": f"Unsupported file type: {filename.split('.')[-1]}. Supported: txt, pdf, docx"}

    except Exception as e:
        logger.error("File extraction failed: %s", e)
        return {"error": "Failed to extract text from file"}

    extracted_text = extracted_text[:MAX_EXTRACTED_CHARS]

    return {
        "filename": file.filename,
        "size": len(content),
        "extracted_text": extracted_text,
        "chars": len(extracted_text),
    }
