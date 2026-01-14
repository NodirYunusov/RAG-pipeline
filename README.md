# RAG-pipeline
import os
import fitz  # PyMuPDF
import docx
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from tqdm import tqdm

# --- CONFIG ---
DATA_DIR = "armright"  # Fayllar joylashgan papka
CHUNK_SIZE = 500  # token / so'zlar bo'yicha approx
CHUNK_OVERLAP = 50

# --- Embedding modeli ---
model = SentenceTransformer('all-MiniLM-L6-v2')

# --- Vector DB yaratish ---
dimension = model.get_sentence_embedding_dimension()
index = faiss.IndexFlatL2(dimension)

# --- Metadata saqlash uchun list ---
metadata_list = []

# --- Helper functions ---
def read_pdf(path):
    text = ""
    doc = fitz.open(path)
    for page in doc:
        text += page.get_text()
    return text

def read_docx(path):
    doc = docx.Document(path)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text

def read_excel(path):
    df = pd.read_excel(path)
    text = ""
    for col in df.columns:
        text += " ".join(df[col].astype(str).tolist()) + "\n"
    return text

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

# --- Fayllarni o'qish ---
all_texts = []
all_meta = []

for root, dirs, files in os.walk(DATA_DIR):
    for file in tqdm(files):
        file_path = os.path.join(root, file)
        ext = file.split('.')[-1].lower()
        try:
            if ext == "pdf":
                text = read_pdf(file_path)
            elif ext == "docx":
                text = read_docx(file_path)
            elif ext in ["xls", "xlsx"]:
                text = read_excel(file_path)
            else:
                continue
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue

        # --- Chunk qilish ---
        chunks = chunk_text(text)
        all_texts.extend(chunks)

        # --- Metadata ---
        for i, chunk in enumerate(chunks):
            all_meta.append({
                "chunk_id": f"{file}_{i}",
                "file_name": file,
                "file_path": file_path,
                "chunk_index": i
            })

# --- Embedding yaratish ---
print("Embedding yaratilyapti...")
embeddings = model.encode(all_texts, convert_to_numpy=True, show_progress_bar=True)

# --- FAISS ga qo'shish ---
index.add(embeddings)
metadata_list.extend(all_meta)

print(f"Vector DB tayyor. Total chunks: {len(all_texts)}")

# --- Test qidiruv ---
query = "Xodimga ta’til berish tartibi"
query_vec = model.encode([query], convert_to_numpy=True)
k = 3
distances, indices = index.search(query_vec, k)
print("Eng mos chunklar:")
for i in indices[0]:
    print(metadata_list[i]["file_name"], "->", all_texts[i][:100], "...")
