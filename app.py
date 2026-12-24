import os
import streamlit as st
from pypdf import PdfReader
from openai import OpenAI
import numpy as np

st.set_page_config(page_title="Chat with PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.write("Upload a PDF and ask questions grounded in its content.")

api_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
if not api_key:
    st.info("Set OPENAI_API_KEY in your environment or Streamlit secrets.")
    st.stop()
client = OpenAI(api_key=api_key)

def chunks(text, size=900, overlap=150):
    words = text.split()
    step = max(1, size - overlap)
    return [" ".join(words[i:i+size]) for i in range(0, len(words), step)]

def embed(texts):
    result = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [item.embedding for item in result.data]

uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
if uploaded:
    reader = PdfReader(uploaded)
    pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    segments = []
    for page_no, page_text in pages:
        for part in chunks(page_text):
            if part.strip():
                segments.append((page_no, part))
    if not segments:
        st.warning("No extractable text found. If the PDF is scanned, run OCR first.")
        st.stop()
    with st.spinner("Indexing PDF..."):
        vectors = embed([part for _, part in segments])
    question = st.chat_input("Ask a question about this PDF")
    if question:
        qvec = np.array(embed([question])[0])
        matrix = np.array(vectors)
        scores = matrix @ qvec / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(qvec) + 1e-10)
        top = np.argsort(scores)[-4:][::-1]
        context = "\n\n".join(f"[Page {segments[i][0]}] {segments[i][1]}" for i in top)
        with st.spinner("Finding an answer..."):
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Answer only from the supplied PDF excerpts. If the answer is not present, say so. Cite page numbers."},
                    {"role": "user", "content": f"PDF excerpts:\n{context}\n\nQuestion: {question}"}
                ]
            )
        st.markdown(response.choices[0].message.content)
        with st.expander("Retrieved PDF excerpts"):
            st.write(context)
