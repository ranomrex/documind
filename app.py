import streamlit as st
import tempfile
from rag import build_rag, query

st.title("DocuMind — Document Q&A")

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(uploaded.read())
        path = f.name

    with st.spinner("Processing document..."):
        chain = build_rag(path)
    st.success("Ready! Ask your question below.")

    question = st.text_input("Ask something about the document")
    if question:
        answer, pages = query(chain, question)
        st.write("**Answer:**", answer)
        st.write("**Source pages:**", sorted(pages))