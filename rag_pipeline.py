import io
import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions
from pptx import Presentation

# STEM-aware embeddings (fast on CPU, ~130MB)
bge_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5",
    device="cpu"
)

chroma_client = chromadb.PersistentClient(path="./data/chroma_db")
collection = chroma_client.get_or_create_collection(
    name="pcm_class_notes",
    embedding_function=bge_ef
)

def process_document(uploaded_file):
    full_text = ""
    file_bytes = uploaded_file.getvalue()

    if uploaded_file.name.lower().endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            full_text += page.get_text("text") + "\n"
    elif uploaded_file.name.lower().endswith(".pptx"):
        ppt = Presentation(io.BytesIO(file_bytes))
        for slide in ppt.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    full_text += shape.text + "\n"

    chunk_size = 1000
    overlap = 200
    chunks = []
    for i in range(0, len(full_text), chunk_size - overlap):
        chunk = full_text[i : i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)

    if chunks:
        ids = [f"{uploaded_file.name}_chunk_{i}" for i in range(len(chunks))]
        collection.upsert(documents=chunks, ids=ids)

    return f"Indexed {len(chunks)} chunks from {uploaded_file.name}"

def retrieve_context(user_query, top_k=3):
    if collection.count() == 0:
        return ""

    results = collection.query(query_texts=[user_query], n_results=top_k)
    if not results["documents"] or not results["documents"][0]:
        return ""

    return "\n\nEXTRACTED FROM NOTES\n\n".join(results["documents"][0])