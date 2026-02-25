import os
import re
import fitz
from docx import Document

def clean_text(text: str) -> str:
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    return text.strip()

def normalize_key(filename: str):
    return (
        filename.lower()
        .replace("_", " ")
        .replace(".pdf", "")
        .replace(".docx", "")
        .strip()
    )

def parse_documents(folder_path: str):
    parsed_docs = []

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if filename.lower().endswith(".pdf"):
            with fitz.open(file_path) as doc:
                full_text = ""
                for page_num, page in enumerate(doc):
                    full_text += page.get_text("text") + "\n"

                full_text = clean_text(full_text)

                parsed_docs.append({
                    "text": full_text,
                    "document_id": filename,
                    "policy_key": normalize_key(filename),
                    "file_type": "pdf"
                })

        elif filename.lower().endswith(".docx"):
            doc = Document(file_path)
            full_text = "\n".join([p.text for p in doc.paragraphs])
            full_text = clean_text(full_text)

            parsed_docs.append({
                "text": full_text,
                "document_id": filename,
                "policy_key": normalize_key(filename),
                "file_type": "docx"
            })

    print(f"Parsed {len(parsed_docs)} policies.")
    return parsed_docs