import hashlib
import streamlit as st
from core import extract_chunks, retrieve, build_messages
from llm import embed, chat

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄")
st.title("AI PDF Question-Answering")
st.caption("Local embeddings • cosine similarity • page references")
file = st.file_uploader("Upload a text-based PDF", type=["pdf"])
if file:
    data = file.getvalue()
    key = hashlib.sha256(data).hexdigest()
    if st.button("Index document"):
        try:
            if len(data) > 10*1024*1024:
                raise ValueError("Maximum PDF size is 10 MB.")
            chunks = extract_chunks(data)
            if not chunks:
                raise ValueError("No text found. Scanned PDFs require OCR.")
            if len(chunks)>500:
                raise ValueError("Use a shorter PDF (maximum 500 chunks).")
            with st.spinner("Creating embeddings..."):
                vectors = []
                for i in range(0,len(chunks),16):
                    vectors.extend(embed([c["text"] for c in chunks[i:i+16]]))
            st.session_state.index = (key, chunks, vectors)
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")
    index = st.session_state.get("index")
    if index and index[0] == key:
        st.success(f"Indexed {len(index[1])} passages.")
        question = st.text_input("Ask a question about the PDF")
        if st.button("Answer") and question.strip():
            try:
                with st.spinner("Retrieving evidence and generating answer..."):
                    hits = retrieve(index[1], index[2], embed([question])[0])
                    answer = chat(build_messages(question, hits))
                st.write(answer)
                with st.expander("Retrieved evidence"):
                    for hit in hits:
                        st.markdown(f"**Page {hit['page']} • similarity {hit['score']:.2f}**")
                        st.text(hit["text"])
            except Exception as exc:
                st.error(f"Answer failed: {exc}")
