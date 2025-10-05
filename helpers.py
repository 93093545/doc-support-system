import os
import faiss
import numpy as np
import nltk

# --- Use the Transformers pipeline directly ---
from transformers import pipeline

# --- Existing Imports ---
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# -------------------------------
# Ensure NLTK punkt data is available (Unchanged)
# -------------------------------
try:
    nltk.data.find("tokenizers/punkt")
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    print("NLTK 'punkt' or 'punkt_tab' not found. Downloading...")
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

# -------------------------------
# Data Loading and Chunking (Unchanged)
# -------------------------------
def load_pdf_text(file_path):
    reader = PdfReader(file_path)
    text = "".join(page.extract_text() or "" for page in reader.pages)
    return text

def load_txt_text(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def load_url_text(url):
    try:
        response = requests.get(url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for script_or_style in soup(["script", "style"]):
            script_or_style.decompose()
        return ' '.join(soup.stripped_strings)
    except requests.RequestException as e:
        print(f"Error fetching URL {url}: {e}")
        return ""

def chunk_text(text):
    chunks = text.split('\n\n')
    final_chunks = []
    for chunk in chunks:
        combined_sub_chunks = " ".join([c.strip() for c in chunk.split('\n') if c.strip()])
        if combined_sub_chunks:
            final_chunks.append(combined_sub_chunks)
    return final_chunks

def ingest_sources(files=None, urls=None, texts=None):
    all_content = []
    if files:
        for file_obj in files:
            file_path = file_obj.name
            if file_path.endswith(".pdf"):
                all_content.append(load_pdf_text(file_path))
            elif file_path.endswith(".txt"):
                all_content.append(load_txt_text(file_path))
    if urls:
        for url in urls:
            all_content.append(load_url_text(url))
    if texts:
        all_content.extend(texts)
    full_text = "\n\n".join(filter(None, all_content))
    return chunk_text(full_text)

# ----------------------------------------------------
# CORE LOGIC: Retriever Class with Improved Generation
# ----------------------------------------------------
class Retriever:
    def __init__(self, embedding_model_name='all-MiniLM-L6-v2', qa_model_name='google/flan-t5-base'):
        print("Initializing Retriever with local Hugging Face models...")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        print(f"Loading generative model: {qa_model_name}...")
        
        # --- **NEW: Add decoding parameters to prevent looping** ---
        self.qa_pipeline = pipeline(
            "text2text-generation",
            model=qa_model_name,
            tokenizer=qa_model_name,
            max_new_tokens=250,
            # Add these parameters to improve generation quality
            temperature=0.7,
            top_p=0.95,
            repetition_penalty=1.15
        )
        
        self.chunks = []
        self.index = None
        print("Retriever initialized successfully.")

    def build_index(self, chunks):
        self.chunks = chunks
        if not self.chunks:
            print("No chunks to index.")
            return
        print(f"Generating embeddings for {len(self.chunks)} chunks...")
        embeddings = self.embedding_model.encode(self.chunks, show_progress_bar=True)
        embedding_dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.index.add(np.array(embeddings, dtype=np.float32))
        print("FAISS index built successfully.")

    def retrieve_and_answer(self, question, top_k=3):
        if self.index is None:
            return "No index has been built. Please ingest sources first.", ""
        
        print(f"Searching for answer to: '{question}'")
        question_embedding = self.embedding_model.encode([question])
        _, indices = self.index.search(np.array(question_embedding, dtype=np.float32), k=top_k)
        print("INDICES : ")
        context_chunks = [self.chunks[i] for i in indices[0]]
        context = "\n---\n".join(context_chunks)
        
        prompt = f"""
ROLE: You are a factual answering assistant. You must follow these rules:
1. Answer the user's question based *only* on the `CONTEXT` provided.
2. Do not use any outside knowledge.
3. If the `CONTEXT` does not contain the answer, you MUST respond with the exact words: "Insufficient Information."

CONTEXT:
---
{context}
---

QUESTION: {question}

ANSWER:
        """
        
        print("Invoking local generative model...")
        result = self.qa_pipeline(prompt)
        generated_answer = result[0]['generated_text']
        
        answer_lower = generated_answer.lower()
        if "insufficient information" in answer_lower or \
           "not available" in answer_lower or \
           "not found in the context" in answer_lower:
            final_answer = "Insufficient Information"
        else:
            final_answer = generated_answer
            
        return final_answer, context