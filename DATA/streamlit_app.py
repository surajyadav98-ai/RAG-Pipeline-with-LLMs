import os
import uuid
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

# ---------------------------
# Page setup
# ---------------------------
st.set_page_config(page_title="RAG Pipeline | Suraj Yadav", page_icon="📄", layout="wide")

# ---------------------------
# Custom styling
# ---------------------------
st.markdown("""
    <style>
        .main {
            background-color: #0e1117;
        }
        .stApp {
            background: linear-gradient(180deg, #0e1117 0%, #131722 100%);
        }
        h1 {
            font-weight: 800;
            background: linear-gradient(90deg, #6C5CE7, #00cec9);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            padding-bottom: 0.2rem;
        }
        .subtitle {
            color: #9aa5b1;
            font-size: 1rem;
            margin-top: -0.8rem;
            margin-bottom: 1.5rem;
        }
        .step-card {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1rem;
        }
        .step-badge {
            display: inline-block;
            background: linear-gradient(90deg, #6C5CE7, #00cec9);
            color: white;
            font-weight: 700;
            border-radius: 50%;
            width: 28px;
            height: 28px;
            text-align: center;
            line-height: 28px;
            margin-right: 10px;
            font-size: 0.9rem;
        }
        .answer-box {
            background: rgba(0, 206, 201, 0.08);
            border-left: 4px solid #00cec9;
            border-radius: 10px;
            padding: 1.2rem 1.5rem;
            margin-top: 0.5rem;
        }
        div.stButton > button {
            background: linear-gradient(90deg, #6C5CE7, #00cec9);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 1.2rem;
            font-weight: 600;
            transition: 0.2s;
        }
        div.stButton > button:hover {
            opacity: 0.85;
            transform: translateY(-1px);
        }
        .footer {
            position: fixed;
            left: 0;
            bottom: 0;
            width: 100%;
            text-align: center;
            padding: 0.6rem 0;
            font-size: 0.85rem;
            color: #9aa5b1;
            background: rgba(14, 17, 23, 0.9);
            backdrop-filter: blur(6px);
            border-top: 1px solid rgba(255,255,255,0.08);
            z-index: 999;
        }
        .footer span {
            color: #ff6b81;
        }
    </style>
""", unsafe_allow_html=True)

st.title("📄 RAG Pipeline")
st.markdown('<p class="subtitle">PDF Q&A powered by ChromaDB + Groq / Gemini</p>', unsafe_allow_html=True)

# ---------------------------
# Load embedding model once
# ---------------------------
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()

# ---------------------------
# VectorManager (same pattern as your notebook)
# ---------------------------
class VectorManager:
    def __init__(self, persist_directory="vector_store", collection_name="pdf_documents"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.collection = None
        self.client = None
        self.initialize_store()

    def initialize_store(self):
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "vector store collection for pdf embedding in RAG"},
        )

    def add_documents(self, documents, embeddings):
        # store => id, embedding, document, metadata
        ids = []
        all_metadata = []
        document_content = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4()}"
            ids.append(doc_id)

            metadata = dict(doc["metadata"])
            metadata["content_length"] = len(doc["page_content"])
            metadata["doc_index"] = i
            all_metadata.append(metadata)

            document_content.append(doc["page_content"])
            embeddings_list.append(embedding.tolist())

        self.collection.add(
            ids=ids,
            metadatas=all_metadata,
            documents=document_content,
            embeddings=embeddings_list,
        )
        return len(document_content)

    def count(self):
        return self.collection.count() if self.collection else 0


# ---------------------------
# Embedding manager wrapper (so RAGRetriever matches your notebook exactly)
# ---------------------------
class EmbeddingManager:
    def __init__(self, model):
        self.model = model

    def generate_embedding(self, texts):
        return self.model.encode(texts)


# ---------------------------
# RAGRetriever (exact same logic as your notebook)
# ---------------------------
class RAGRetriever:
    def __init__(self, embedding_manager, vector_store):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def retrieve(self, query, top_k=5, score_threshold=0.0):
        # query => embedding
        query_embeddings = self.embedding_manager.generate_embedding([query])[0]

        # semantic search
        results = self.vector_store.collection.query(
            query_embeddings=[query_embeddings.tolist()],
            n_results=top_k,
        )

        # cosine similarity
        retrieved_docs = []

        if results["documents"] and results["documents"][0]:
            ids = results["ids"][0]
            metadatas = results["metadatas"][0]
            documents = results["documents"][0]
            distances = results["distances"][0]

            for i, (doc_id, metadata, document, distance) in enumerate(zip(ids, metadatas, documents, distances)):
                similarity_score = 1 - distance

                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        "id": doc_id,
                        "document": document,
                        "metadata": metadata,
                        "distance": distance,
                        "similarity_score": similarity_score,
                        "rank": i + 1,
                    })
        return retrieved_docs

# ---------------------------
# Helper: extract text + chunk
# ---------------------------
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def chunk_text(text, source_name, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_text_str = " ".join(words[i:i + chunk_size])
        chunks.append({
            "page_content": chunk_text_str,
            "metadata": {"source": source_name},
        })
        i += chunk_size - overlap
    return chunks

# ---------------------------
# Generate answer using selected LLM (same as your generate_output)
# ---------------------------
def generate_output(query, retriever, llm, top_k=3):
    result = retriever.retrieve(query, top_k)
    context = "\n".join([doc["document"] for doc in result]) if result else ""

    if not context:
        return "No relevant context found for the given query.", result

    prompt = f"""use given context to generate the answer for the query
    Context : {context}
    Query : {query}"""

    response = llm.invoke(prompt)
    return response.content, result

# ---------------------------
# Sidebar settings
# ---------------------------
st.sidebar.header("⚙️ Settings")
llm_choice = st.sidebar.selectbox("Choose LLM Provider", ["Groq", "Gemini"])
groq_key = st.sidebar.text_input("Groq API Key", type="password")
gemini_key = st.sidebar.text_input("Google API Key", type="password")
top_k = st.sidebar.slider("Top-K documents to retrieve", 1, 5, 3)

# ---------------------------
# Initialize VectorManager once per session
# ---------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorManager()

if "rag_retriever" not in st.session_state:
    embedding_manager = EmbeddingManager(embedder)
    st.session_state.rag_retriever = RAGRetriever(embedding_manager, st.session_state.vector_store)

st.sidebar.markdown(f"**Docs in collection:** {st.session_state.vector_store.count()}")

# ---------------------------
# Upload PDFs
# ---------------------------
st.markdown('<div class="step-card"><span class="step-badge">1</span><b>Upload PDFs</b></div>', unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "Upload your PDF documents", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed"
)

if uploaded_files and st.button("📥 Process PDFs"):
    with st.spinner("Extracting, chunking and embedding documents..."):
        all_chunks = []
        for file in uploaded_files:
            text = extract_text_from_pdf(file)
            chunks = chunk_text(text, source_name=file.name)
            all_chunks.extend(chunks)

        texts = [c["page_content"] for c in all_chunks]
        embeddings = embedder.encode(texts)

        added = st.session_state.vector_store.add_documents(all_chunks, embeddings)
        st.success(f"Added {added} chunks to ChromaDB. Total in collection: {st.session_state.vector_store.count()}")

# ---------------------------
# Query section
# ---------------------------
st.markdown('<div class="step-card"><span class="step-badge">2</span><b>Ask a question</b></div>', unsafe_allow_html=True)
query = st.text_input("Enter your query", label_visibility="collapsed", placeholder="e.g. What is RAG?")

if st.button("✨ Get Answer"):
    if st.session_state.vector_store.count() == 0:
        st.warning("Please upload and process PDFs first.")
    elif not query:
        st.warning("Please enter a query.")
    else:
        try:
            if llm_choice == "Groq":
                if not groq_key:
                    st.error("Please enter your Groq API key in the sidebar.")
                    st.stop()
                llm = ChatGroq(
                    api_key=groq_key,
                    model="openai/gpt-oss-120b",
                    temperature=0.2,
                    max_tokens=1024,
                )
            else:
                if not gemini_key:
                    st.error("Please enter your Google API key in the sidebar.")
                    st.stop()
                llm = ChatGoogleGenerativeAI(
                    google_api_key=gemini_key,
                    model="gemini-2.5-flash",
                    temperature=0.2,
                    max_tokens=1024,
                )

            with st.spinner(f"Retrieving context and generating answer using {llm_choice}..."):
                answer, retrieved_docs = generate_output(
                    query, st.session_state.rag_retriever, llm, top_k=top_k
                )

            st.markdown(f'<div class="answer-box"><b>💡 Answer</b><br><br>{answer}</div>', unsafe_allow_html=True)

            with st.expander("🔍 Retrieved context (debug view)"):
                for doc in retrieved_docs:
                    st.markdown(f"**Rank {doc['rank']} | similarity: {doc['similarity_score']:.3f}**")
                    st.text(doc["document"][:500] + "...")

        except Exception as e:
            st.error(f"Error: {e}")

# ---------------------------
# Footer
# ---------------------------
st.markdown(
    '<div class="footer">Built with <span>❤</span> by <b>Suraj Yadav</b></div>',
    unsafe_allow_html=True,
)