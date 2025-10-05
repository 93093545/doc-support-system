# 📚 Documentation Support Agent (RAG)

This project is a Python-based agent that allows end-users to create a chatbot that answers questions based *strictly* on the content of documents they provide. It uses a Retrieval-Augmented Generation (RAG) pipeline to ensure answers are factual and grounded in the source material, with minimal to zero hallucination.

The user can ingest information from local PDF/TXT files, web page URLs, or by pasting text directly. The agent then uses this information as its sole knowledge base.

**Core Technologies:** `Gradio`, `Hugging Face Transformers`, `Sentence-Transformers`, `FAISS`.

---

### ## ⚠️ Important Note on Answer Quality

This agent is designed to run completely on your local machine, using the open-source **`google/flan-t5-base`** model. This provides excellent privacy and means there are no API costs.

However, there is a trade-off. `flan-t5-base` is a relatively **small model**. While capable, its ability to understand nuance and generate perfectly fluent, accurate answers is not as powerful as massive, state-of-the-art models like Google's Gemini or OpenAI's GPT-4.

You may occasionally encounter answers that are not perfectly phrased or fail to correctly identify that the information is missing. **This is an expected limitation of using a smaller model.**

The performance can be significantly improved by:
1.  **Using a Larger Model:** Swapping `flan-t5-base` for a larger local model (like `flan-t5-large` or `flan-t5-xl`) if you have the hardware (a powerful GPU with lots of VRAM).
2.  **Using an API-based Model:** Modifying the code to call a powerful external API (like Google Gemini) would provide state-of-the-art answer quality.
3.  **Fine-Tuning:** For very specific domains, fine-tuning the model on a dedicated dataset would dramatically increase its accuracy.

---

### ## Features

* **Multi-Source Ingestion:** Accepts PDFs, TXT files, URLs, and pasted text.
* **Semantic Search:** Uses text embeddings and a FAISS vector store to find the most relevant passages, understanding meaning beyond just keywords.
* **Generative Answering:** Uses a local `Flan-T5` model to generate natural, conversational answers from the retrieved text.
* **Source Highlighting:** Displays the single most relevant source passage used to generate the answer for transparency.
* **Robust Guardrails:** A strict prompt and a code-based check work to ensure the model says "Insufficient Information" if the answer is not in the provided documents.
* **Web Interface:** A simple and intuitive UI built with Gradio.

---

### ## Setup and Installation

**1. Prerequisites**
* Python 3.8 or higher
* `git` (optional, for cloning)

**2. Clone the Repository**
```bash
git clone <your-repo-url>
cd <your-repo-directory>
```
Alternatively, just save `app.py` and `helpers.py` in the same directory.

**3. Set Up a Virtual Environment**
It's highly recommended to use a virtual environment to manage dependencies.
```bash
# For Windows
python -m venv .venv
.\.venv\Scripts\activate

# For macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

**4. Install Dependencies**
Install all the required Python libraries using the `requirements.txt` file.
```bash
pip install -r requirements.txt
```

---

### ## How to Run

Once the setup is complete, run the Gradio application with the following command:
```bash
python app.py
```
This will start a local web server. Open the URL displayed in your terminal (usually `http://127.0.0.1:7860`) in your web browser to use the agent.

### ## How to Use

1.  **Ingest Sources:** In the first tab, upload a file, enter a URL, or paste text. Click the **"Ingest & Build Index"** button and wait for the "Ready" status message.
2.  **Ask Questions:** Switch to the second tab. Type your question in the textbox and press Enter or click **"Send"**. The answer and its source will appear in the chat window.