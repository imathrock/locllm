import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
print(pytesseract.get_tesseract_version())

from sentence_transformers import SentenceTransformer
import chromadb
import pypdf
from pathlib import Path
from PIL import Image

model = SentenceTransformer('all-MiniLM-L6-v2')
db = chromadb.PersistentClient(path="./chroma_db")
col = db.get_or_create_collection("docs")

def chunk(text, size=512):
    words = text.split()
    for i in range(0, len(words), size-50):
        yield ' '.join(words[i:i+size])

def ingest(path):
    p = Path(path)
    
    if p.suffix == '.pdf':
        reader = pypdf.PdfReader(str(p))
        text = '\n'.join(page.extract_text() for page in reader.pages)
    elif p.suffix.lower() in ['.png', '.jpg', '.jpeg']:
        text = pytesseract.image_to_string(Image.open(p))
    else:
        text = p.read_text()
    
    for i, c in enumerate(chunk(text)):
        col.add(
            ids=[f"{p.stem}_{i}"],
            embeddings=[model.encode(c).tolist()],
            documents=[c],
            metadatas=[{"source": str(p)}]
        )
    print(f"Ingested {p.name}")

if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        ingest(path)