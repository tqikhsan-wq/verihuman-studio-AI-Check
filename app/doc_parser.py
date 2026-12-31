"""
Document text extractor for .txt, .md, .csv, .docx, and .pdf files.
"""

from __future__ import annotations

import io
import os
import re
from typing import Dict


SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".docx", ".pdf"}
MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> Dict[str, object]:
    """Extract clean readable text from uploaded document bytes."""
    if not filename:
        raise ValueError("Nama file tidak valid.")
    if len(raw_bytes) == 0:
        raise ValueError("File kosong (0 byte).")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise ValueError("Ukuran file melebihi batas maksimal 15 MB.")

    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Format '{ext}' belum didukung. Gunakan file: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    meta: Dict[str, object] = {"filename": filename, "extension": ext, "size_bytes": len(raw_bytes)}

    if ext in {".txt", ".md", ".csv"}:
        text = _decode_plain_text(raw_bytes)
        meta["pages"] = 1
    elif ext == ".docx":
        text, para_count = _extract_docx(raw_bytes)
        meta["paragraphs"] = para_count
    elif ext == ".pdf":
        text, page_count = _extract_pdf(raw_bytes)
        meta["pages"] = page_count
    else:
        raise ValueError(f"Format tidak dikenali: {ext}")

    text = text.strip()
    if not text:
        raise ValueError("Tidak ada teks yang dapat diekstrak dari dokumen ini (mungkin PDF hasil scan gambar).")

    meta["char_count"] = len(text)
    meta["word_count"] = len(text.split())
    return {"text": text, "meta": meta}


def _decode_plain_text(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _extract_docx(raw_bytes: bytes) -> tuple[str, int]:
    import docx

    doc = docx.Document(io.BytesIO(raw_bytes))
    blocks = []
    for p in doc.paragraphs:
        s = p.text.strip()
        if s:
            blocks.append(s)
    # Also extract table cells if document uses tables
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            # Deduplicate merged cells
            dedup = []
            for c in cells:
                if not dedup or dedup[-1] != c:
                    dedup.append(c)
            if dedup:
                blocks.append(" | ".join(dedup))
    return "\n\n".join(blocks), len(blocks)


def _extract_pdf(raw_bytes: bytes) -> tuple[str, int]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw_bytes))
    pages_text = []
    for page in reader.pages:
        t = page.extract_text() or ""
        # Rejoin hyphenated line-wrapped words in PDFs
        t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)
        # Convert single intra-paragraph linebreaks to spaces while keeping blank lines
        t = re.sub(r"(?<![.\n!?])\n(?=[a-z0-9])", " ", t)
        t = re.sub(r"[ \t]{2,}", " ", t).strip()
        if t:
            pages_text.append(t)
    return "\n\n".join(pages_text), len(reader.pages)
