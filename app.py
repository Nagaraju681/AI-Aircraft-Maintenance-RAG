
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

st.set_page_config(
    page_title="AI Aircraft Maintenance Assistant",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ AI Aircraft Maintenance Knowledge Assistant")
st.caption("Powered by Hybrid RAG | Vector Search + BM25 + FAA Diagrams")

# File paths
PDF_PATH = "data/amtg_handbook.pdf"
DB_PATH = "data/aircraft_chroma_db"
DIAGRAM_PATH = "data/selected_diagrams"


@st.cache_resource
def load_rag_system():

    # Load PDF for BM25 keyword retrieval
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    # Split documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    # Load embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load existing ChromaDB
    vectorstore = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings,
        collection_name="aircraft_maintenance"
    )

    # Vector retriever
    vector_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # BM25 keyword retriever
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 4

    # Hybrid retriever
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )

    # Groq LLM
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0
    )

    # Prompt
    prompt = ChatPromptTemplate.from_template("""
You are an educational aircraft maintenance knowledge assistant.

Answer the question using ONLY the provided handbook context.

If the answer is not available in the context, say:
"I could not find this information in the provided handbook."

Explain answers clearly and include relevant source page numbers.

Context:
{context}

Question:
{question}

Answer:
""")

    return hybrid_retriever, llm, prompt


# Check API key and PDF
if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Please check your .env file.")
    st.stop()

if not os.path.exists(PDF_PATH):
    st.error(f"PDF not found: {PDF_PATH}")
    st.stop()

if not os.path.exists(DB_PATH):
    st.error(f"ChromaDB not found: {DB_PATH}")
    st.stop()

if not os.path.exists(DIAGRAM_PATH):
    st.error(f"Diagram folder not found: {DIAGRAM_PATH}")
    st.stop()


# Load RAG system
try:
    with st.spinner("Loading Aircraft Maintenance RAG system..."):
        retriever, llm, prompt = load_rag_system()

    st.success("Hybrid RAG system is ready!")

except Exception as e:
    st.error(f"System loading failed: {e}")
    st.stop()


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User question
question = st.chat_input("Ask an aircraft maintenance question...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching the FAA handbook..."):

            try:
                # Hybrid retrieval
                retrieved_docs = retriever.invoke(question)

                # Prepare context
                context = "\n\n".join(
                    doc.page_content for doc in retrieved_docs
                )

                # Generate answer
                formatted_prompt = prompt.format(
                    context=context,
                    question=question
                )

                response = llm.invoke(formatted_prompt)

                answer = response.content

                st.markdown(answer)

                # Get source page numbers
                source_pages = sorted(set(
                    doc.metadata.get("page", 0) + 1
                    for doc in retrieved_docs
                ))

                # Display source pages
                st.markdown("### 📚 Source Pages")
                st.write(", ".join(map(str, source_pages)))

                # Find matching diagrams
                diagram_pages = []

                for page_number in source_pages:

                    image_path = os.path.join(
                        DIAGRAM_PATH,
                        f"page_{page_number}.png"
                    )

                    if os.path.exists(image_path):
                        diagram_pages.append(
                            (page_number, image_path)
                        )

                # Display matching diagrams
                st.markdown("### ✈️ Relevant FAA Handbook Diagrams")

                if diagram_pages:

                    for i in range(0, len(diagram_pages), 2):

                        columns = st.columns(2)

                        for j in range(2):

                            index = i + j

                            if index < len(diagram_pages):

                                page_number, image_path = diagram_pages[index]

                                with columns[j]:

                                    st.image(
                                        image_path,
                                        caption=f"FAA Handbook Page {page_number}",
                                        use_container_width=True
                                    )

                else:
                    st.info(
                        "No selected diagram images were found "
                        "for the retrieved source pages."
                    )

                st.caption(
                    "Educational reference only. Always follow approved "
                    "aircraft maintenance documentation and qualified "
                    "aviation professionals."
                )

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Error generating answer: {e}")
