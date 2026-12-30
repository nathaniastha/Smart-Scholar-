"""
Smart Scholar AI - Python Document Parser Service
Handles PDF, TXT, Markdown, and JSON document ingestion and section extraction.
"""

import io
import time
from pypdf import PdfReader

def parse_pdf_bytes(file_bytes: bytes, filename: str) -> dict:
    try:
        pdf_file = io.BytesIO(file_bytes)
        reader = PdfReader(pdf_file)
        text_content = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_content.append(f"Section {i+1}:\n{page_text}")
        
        full_text = "\n\n".join(text_content)
        title = filename.replace('.pdf', '').replace('_', ' ').title()
        
        return {
            "id": f"doc-pdf-{int(time.time())}",
            "title": title,
            "authors": "PDF Document Author",
            "journal": "Uploaded PDF File",
            "category": "PDF Document",
            "uploadDate": time.strftime("%Y-%m-%d"),
            "tags": ["PDF", "Uploaded"],
            "summary": full_text[:260] + "...",
            "content": full_text
        }
    except Exception as e:
        print(f"Error reading PDF with pypdf: {e}")
        text_decoded = file_bytes.decode('utf-8', errors='ignore')
        return parse_text_content(text_decoded, filename)

def parse_text_content(text: str, filename: str) -> dict:
    title = filename.replace('.txt', '').replace('.md', '').replace('_', ' ').title()
    return {
        "id": f"doc-txt-{int(time.time())}",
        "title": title or "Uploaded Notes",
        "authors": "Student / Researcher",
        "journal": "Custom File",
        "category": "Notes & Papers",
        "uploadDate": time.strftime("%Y-%m-%d"),
        "tags": ["Text", "Indexed"],
        "summary": text[:260] + "...",
        "content": text
    }
