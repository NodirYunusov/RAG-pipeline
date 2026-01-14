# RAG-pipeline
# =========================
# 1️⃣ Kutubxonalar
# =========================
!pip install faiss-cpu sentence-transformers pymupdf tqdm

import fitz  # PyMuPDF
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# =========================
# 2️⃣ Hujjatlarni o'qish (PDF misoli)
# =========================
def load_pdf(path):
    """PDF fayldan har bir sahifani dictionary ko'rinishida olish"""
    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        pages.append({
            "text": page.get_text(),
            "page": i + 1,
            "source": path
        })
    return pages

# =========================
# 3️⃣ Text chunk qilish
# =========================
def chunk_text(text, chunk_size=500, overlap=100):
    """Matnni kichik bo'laklarga bo'lish, overlap bilan"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

# =========================
# 4️⃣ Hujjatlarni chunk + metadata bilan tayyorlash
# =========================
documents = []
metadata = []

pdf_files = ["safety_rules.pdf", "tech_process.pdf"]  # sizning PDF fayllar

for pdf in pdf_files:
    pages = load_pdf(pdf)
    for page in pages:
        chunks = chunk_text(page["text"])
        for chunk in chunks:
            documents.append(chunk)
            metadata.append({
                "source": page["source"],
                "page": page["page"]
            })

# =========================
# 5️⃣ Embedding yaratish (multilingual-e5, 768 dim)
# =========================
model = SentenceTransformer("intfloat/multilingual-e5-base")

# Har bir chunk boshiga 'passage:' qo'shish
passages = ["passage: " + d for d in documents]

# Embedding
embeddings = model.encode(passages, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

# =========================
# 6️⃣ Cosine similarity uchun normalize
# =========================
faiss.normalize_L2(embeddings)

# =========================
# 7️⃣ FAISS IndexFlatIP yaratish
# =========================
dim = 768
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

# =========================
# 8️⃣ Qidiruv funksiyasi
# =========================
def search(question, k=5):
    """Savol berilganda eng yaqin k chunkni FAISS orqali topish"""
    query = model.encode(
        ["query: " + question],
        normalize_embeddings=True
    ).astype("float32")

    D, I = index.search(query, k)

    results = []
    for idx in I[0]:
        results.append({
            "text": documents[idx],
            "metadata": metadata[idx]
        })
    return results

# =========================
# 9️⃣ Prompt yaratish (LLM uchun)
# =========================
def build_prompt(question, retrieved_chunks):
    """Topilgan chunklarni LLM uchun bitta promptga birlashtirish"""
    context = "\n\n".join([c["text"] for c in retrieved_chunks])

    prompt = f"""
Siz tog'-metallurgiya kombinati uchun yordamchi AI botsiz.
Faqat quyidagi ma'lumotlarga asoslanib javob bering.

Context:
{context}

Savol:
{question}

Agar contextda javob bo‘lmasa, "Hujjatlarda topilmadi" deb ayting.
"""
    return prompt

# =========================
# 10️⃣ Misol: savol berish
# =========================
question = "Olovli pechda ishlashda qanday xavfsizlik qoidalari bor?"
top_chunks = search(question, k=5)
prompt = build_prompt(question, top_chunks)

# Natijani ko'rish
for i, chunk in enumerate(top_chunks):
    print(f"--- Top chunk {i+1} ---")
    print("Text:", chunk["text"][:200], "...")
    print("Metadata:", chunk["metadata"])
    print()
    
print("LLM prompt tayyor:", prompt[:500], "...")
