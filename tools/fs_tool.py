from typing import Dict
import fitz  # for PDFs
import docx  # for Word docs

def process_file(file_path: str) -> Dict:
    """
    Input: path to a file (PDF, TXT, DOCX)
    Output: dict with 'text', 'category'
    """
    ext = file_path.split(".")[-1].lower()
    full_text = ""
    
    if ext == "pdf":
        doc = fitz.open(file_path)
        for page in doc:
            full_text += page.get_text()
            
    elif ext == "txt":
        with open(file_path, "r", encoding="utf-8") as f:
            full_text = f.read()
            
    elif ext in ["doc", "docx"]:
        doc = docx.Document(file_path)
        full_text = "\n".join([para.text for para in doc.paragraphs])
    
    else:
        full_text = f"Unsupported file type: {file_path}"
    

    
    return {"text": full_text}

#print(process_file("AI MINDS Theme Introduction.pdf"))