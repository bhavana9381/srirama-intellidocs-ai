import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline


# -----------------------------
# Load Models
# -----------------------------
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def load_llm():
    return pipeline(
        "text-generation",
        model="google/flan-t5-small"
    )



# -----------------------------
# PDF Text Extraction
# -----------------------------
def extract_text_from_pdfs(uploaded_files):
    text = ""
    for file in uploaded_files:
        reader = PdfReader(file)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content
    return text


# -----------------------------
# Text Chunking
# -----------------------------
def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]


# -----------------------------
# Create Vector Store
# -----------------------------
def create_vector_store(chunks, embed_model):
    embeddings = embed_model.encode(chunks)
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return index, embeddings


# -----------------------------
# Generate Answer using RAG
# -----------------------------
def generate_answer(question, chunks, index, embed_model, llm):
    q_embedding = embed_model.encode([question])
    D, I = index.search(np.array(q_embedding), k=3)

    context = " ".join([chunks[i] for i in I[0]])

    prompt = f"""
    Use the context below to answer the question.

    Context:
    {context}

    Question:
    {question}
    """
    response = llm(prompt, max_new_tokens=200)[0]["generated_text"]
    return response
