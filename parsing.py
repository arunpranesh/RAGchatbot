import os
import fitz
from docx import Document


def parse_documents(folder_path: str):
    parsed_pages = []

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if filename.lower().endswith(".pdf"):
            with fitz.open(file_path) as doc:
                for page_num, page in enumerate(doc):
                    text = page.get_text("text")
                    if text.strip():
                        parsed_pages.append({
                            "text": text,
                            "source": filename,
                            "page": page_num + 1
                        })

        elif filename.lower().endswith(".docx"):
            doc = Document(file_path)
            full_text = []

            for para in doc.paragraphs:
                if para.text.strip():
                    full_text.append(para.text)

            text = "\n".join(full_text)

            if text.strip():
                parsed_pages.append({
                    "text": text,
                    "source": filename,
                    "page": 1
                })

    print(f"Parsed {len(parsed_pages)} documents/pages.")
    return parsed_pages