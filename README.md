# Chat with PDF using RAG

A Streamlit app that lets you upload a PDF and ask questions about its contents. It extracts PDF text, creates embeddings, retrieves relevant passages, and asks an OpenAI model to answer using those passages with page references.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
export OPENAI_API_KEY='your-key'  # Windows PowerShell: $env:OPENAI_API_KEY='your-key'
streamlit run app.py
```

Requires an OpenAI API key. Scanned/image-only PDFs need OCR before upload. Do not commit API keys.