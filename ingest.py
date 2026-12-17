
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode

# 1. Load PDF documents
data_path = "./data"

if not os.path.exists(data_path):
    raise FileNotFoundError("Create a data folder and add your company policy PDF.")

loader = PyPDFDirectoryLoader(data_path)
documents = loader.load()

if not documents:
    raise ValueError("No PDF documents found inside the data folder.")

print("Documents loaded:", len(documents))

# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = text_splitter.split_documents(documents)

print("Total chunks:", len(docs))

# 3. Create dense embeddings
dense_embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# 4. Create sparse embeddings
sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)

# 5. Store documents in Qdrant
qdrant = QdrantVectorStore.from_documents(
    documents=docs,
    embedding=dense_embeddings,
    sparse_embedding=sparse_embeddings,
    path="./qdrant_db",
    collection_name="company_policy",
    retrieval_mode=RetrievalMode.HYBRID,
)

print("Successfully created Qdrant collection!")
print("Collection name: company_policy")
print("Total chunks stored:", len(docs))
