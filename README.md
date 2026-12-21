# AI PDF RAG Assistant

A beginner-friendly retrieval-augmented generation (RAG) project for text-based PDFs. AI-assisted starter implementation; review and run before presenting as your own experience.

## Architecture
PDF → page-aware overlapping chunks → Ollama embeddings → NumPy cosine similarity → top four passages → local LLM → answer with page references.

## Run locally
Install Python 3.11 and [Ollama](https://ollama.com). Start Ollama, then:
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open http://localhost:8501. Upload a text-based PDF, click Index document, then ask a question. A sample text document is included; print it to PDF to try it.

## Tests
`python -m pytest -q` checks ranking and prompt construction without a live model. For manual evaluation ask questions with known page answers and questions not covered by the PDF. Verify citations against the retrieved evidence.

## Docker
`docker build -t pdf-rag .`
`docker run --rm -p 8501:8501 -e OLLAMA_URL=http://host.docker.internal:11434 pdf-rag`
On Linux add `--add-host=host.docker.internal:host-gateway`. Ollama must be reachable from the container.

## Learn and explain
- Embeddings encode text as numerical vectors.
- Cosine similarity ranks vectors by direction; search costs O(n*d) for n chunks of dimension d.
- Chunk overlap preserves context across boundaries.
- RAG supplies evidence at inference time; it does not fine-tune the model.
- Citations are model-generated and must be checked against retrieved passages.

Limitations: no OCR, no persistent vector database, no guaranteed citation accuracy, and no production security guarantees. End-to-end execution requires local verification.
