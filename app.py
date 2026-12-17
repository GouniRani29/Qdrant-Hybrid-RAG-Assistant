
import os
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Load Gemini API Key
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / "config.env", override=True)

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not api_key:
    st.error("Gemini API key not found. Check config.env")
    st.stop()

# 2. Streamlit page configuration
st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="🤖"
)

st.title("🤖 Qdrant Hybrid RAG Assistant")
st.caption("Pre-built Qdrant DB (Dense + BM25) + Gemini 2.5 Flash")

# 3. Connect to Qdrant database
@st.cache_resource
def load_retriever():
    dense_embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    sparse_embeddings = FastEmbedSparse(
        model_name="Qdrant/bm25"
    )

    return QdrantVectorStore.from_existing_collection(
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        path=str(BASE_DIR / "qdrant_db"),
        collection_name="company_policy",
        retrieval_mode=RetrievalMode.HYBRID,
    )

qdrant = load_retriever()

# 4. Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model=model_name,
    temperature=0,
    api_key=api_key
)

# 5. Ask Question
query = st.text_input(
    "Ask a question about the company policy:",
    placeholder="e.g., What is the budget code for AI researchers?"
)

if st.button("Ask") and query:
    with st.spinner("Searching Qdrant Hybrid DB..."):

        relevant_docs = qdrant.similarity_search(
            query,
            k=3
        )

        context = "\n\n".join(
            [doc.page_content for doc in relevant_docs]
        )

        prompt = f"""
        Answer in clean Markdown using ONLY this context:

        {context}

        Question: {query}
        """

        response = llm.invoke(prompt)

        answer = response.content

        if isinstance(answer, list):
            answer = "\n".join(
                item.get("text", "") for item in answer
                if isinstance(item, dict)
            )

        st.markdown("### Answer")
        st.markdown(answer)

        with st.expander("View Retrieved Hybrid Chunks"):
            for i, doc in enumerate(relevant_docs, 1):
                st.markdown(f"**Chunk {i}:**")
                st.write(doc.page_content)
