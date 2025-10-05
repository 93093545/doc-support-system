# app.py

import gradio as gr
# CORRECTED IMPORT: Explicitly import the ingest_sources function
from helpers import Retriever, ingest_sources

# --- Initialize the retriever once at startup ---
retriever = Retriever()

# -----------------------------
# Ingest sources function for UI
# -----------------------------
def ingest_and_build(files, urls, texts, progress=gr.Progress()):
    """
    Wrapper function to handle ingestion from the UI and provide progress feedback.
    """
    global retriever
    # Re-initialize to clear previous data and models
    retriever = Retriever() 
    
    urls_list = [u.strip() for u in urls.split(",") if u.strip()] if urls else []
    texts_list = [t.strip() for t in texts.split("\n") if t.strip()] if texts else []

    progress(0, desc="Starting ingestion...")
    # CORRECTED FUNCTION CALL: Call the function directly
    chunks = ingest_sources(files=files, urls=urls_list, texts=texts_list)
    
    if not chunks:
        return "Ingestion failed. No text could be extracted. Please check your sources."
        
    progress(0.5, desc="Building search index...")
    retriever.build_index(chunks)
    
    return f"✅ Ingested {len(chunks)} chunks. Ready to answer questions."

# -----------------------------
# Gradio UI and Logic
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft(), title="Documentation Support Agent") as demo:
    gr.Markdown("# 📚 Documentation Support Agent")
    gr.Markdown("Upload documents, enter URLs, or paste text, then ask questions based *only* on the provided information.")

    with gr.Tab("1. Ingest Sources"):
        files_input = gr.Files(label="Upload Files (.pdf, .txt)")
        urls_input = gr.Textbox(label="Enter URLs (comma-separated)")
        texts_input = gr.Textbox(label="Paste Texts (one per line)", lines=5)
        ingest_btn = gr.Button("Ingest & Build Index", variant="primary")
        ingest_output = gr.Textbox(label="Status", interactive=False)

    with gr.Tab("2. Ask Questions"):
        chatbot = gr.Chatbot(label="Chat History", elem_id="chatbot", height=500)
        question_input = gr.Textbox(label="Enter your question here", placeholder="Ask a question about your documents...")
        send_btn = gr.Button("Send", variant="primary")

    # --- Event Handlers ---
    ingest_btn.click(
        fn=ingest_and_build, 
        inputs=[files_input, urls_input, texts_input], 
        outputs=ingest_output
    )

    def respond_to_user(question, chat_history):
        """
        Gets an answer from the retriever and formats it for the chatbot.
        """
        answer, sources = retriever.retrieve_and_answer(question)
        
        # Format the response to include sources in a clean way
        formatted_answer = f"{answer}\n\n---\n*Sources used to generate this answer:*\n\n> {sources.replace('---', '---')}"
        
        chat_history.append((question, formatted_answer))
        return chat_history, "" # Return updated history and clear the textbox

    question_input.submit(
        fn=respond_to_user, 
        inputs=[question_input, chatbot], 
        outputs=[chatbot, question_input]
    )
    send_btn.click(
        fn=respond_to_user, 
        inputs=[question_input, chatbot], 
        outputs=[chatbot, question_input]
    )

demo.launch(debug=True)