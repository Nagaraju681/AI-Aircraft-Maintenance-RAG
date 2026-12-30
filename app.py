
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


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Aircraft Maintenance Assistant",
    page_icon="✈️",
    layout="wide"
)

# Load local environment variables
load_dotenv()

# Get Groq API key from Streamlit Secrets or local .env
try:
    GROQ_API_KEY = st.secrets.get(
        "GROQ_API_KEY",
        os.getenv("GROQ_API_KEY")
    )
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# --------------------------------------------------
# 2. APPLICATION TITLE
# --------------------------------------------------

st.title("✈️ AI Aircraft Maintenance Knowledge Assistant")

st.caption(
    "Powered by Hybrid RAG | Vector Search + BM25 + FAA Diagrams"
)


# --------------------------------------------------
# 3. FILE PATHS
# --------------------------------------------------

PDF_PATH = "data/amtg_handbook.pdf"

DB_PATH = "data/aircraft_chroma_db"

DIAGRAM_PATH = "data/selected_diagrams"


# --------------------------------------------------
# 4. VALIDATE REQUIRED FILES
# --------------------------------------------------

if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY is missing. "
        "Please configure it in Streamlit Secrets or your .env file."
    )
    st.stop()

if not os.path.isfile(PDF_PATH):
    st.error(f"FAA Handbook PDF not found: {PDF_PATH}")
    st.stop()

if not os.path.isdir(DB_PATH):
    st.error(f"ChromaDB folder not found: {DB_PATH}")
    st.stop()

if not os.path.isdir(DIAGRAM_PATH):
    st.error(f"FAA diagrams folder not found: {DIAGRAM_PATH}")
    st.stop()


# --------------------------------------------------
# 5. LOAD HYBRID RAG SYSTEM
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_rag_system(api_key):

    # Load FAA Handbook PDF
    loader = PyPDFLoader(PDF_PATH)

    documents = loader.load()

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    # Load HuggingFace embedding model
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

    # Hybrid retrieval
    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            vector_retriever,
            bm25_retriever
        ],
        weights=[0.5, 0.5]
    )

    # Groq LLM
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=api_key,
        temperature=0
    )

    # RAG prompt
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


# --------------------------------------------------
# 6. INITIALIZE RAG SYSTEM
# --------------------------------------------------

try:

    with st.spinner(
        "Loading Aircraft Maintenance RAG system..."
    ):

        retriever, llm, prompt = load_rag_system(
            GROQ_API_KEY
        )

    st.success("Hybrid RAG system is ready!")

except Exception as e:

    st.error(f"System loading failed: {e}")

    st.stop()


# --------------------------------------------------
# 7. CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------------------------
# 8. USER QUESTION
# --------------------------------------------------

question = st.chat_input(
    "Ask an aircraft maintenance question..."
)


if question:

    # Save user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)


    # --------------------------------------------------
    # 9. GENERATE ANSWER
    # --------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching the FAA handbook..."
        ):

            try:

                # Hybrid retrieval
                retrieved_docs = retriever.invoke(
                    question
                )

                # Prepare context
                context = "\n\n".join(
                    doc.page_content
                    for doc in retrieved_docs
                )

                # Generate response
                formatted_prompt = prompt.format(
                    context=context,
                    question=question
                )

                response = llm.invoke(
                    formatted_prompt
                )

                answer = response.content

                # Display answer
                st.markdown(answer)


                # --------------------------------------------------
                # 10. SOURCE PAGE NUMBERS
                # --------------------------------------------------

                source_pages = sorted(
                    set(
                        doc.metadata.get("page", 0) + 1
                        for doc in retrieved_docs
                    )
                )

                st.markdown("### 📚 Source Pages")

                st.write(
                    ", ".join(
                        map(str, source_pages)
                    )
                )


                # --------------------------------------------------
                # 11. FIND MATCHING DIAGRAMS
                # --------------------------------------------------

                diagram_pages = []

                for page_number in source_pages:

                    image_path = os.path.join(
                        DIAGRAM_PATH,
                        f"page_{page_number}.png"
                    )

                    if os.path.isfile(image_path):

                        diagram_pages.append(
                            (page_number, image_path)
                        )


                # --------------------------------------------------
                # 12. DISPLAY FAA DIAGRAMS
                # --------------------------------------------------

                st.markdown(
                    "### ✈️ Relevant FAA Handbook Diagrams"
                )

                if diagram_pages:

                    for i in range(
                        0,
                        len(diagram_pages),
                        2
                    ):

                        columns = st.columns(2)

                        for j in range(2):

                            index = i + j

                            if index < len(diagram_pages):

                                page_number, image_path = (
                                    diagram_pages[index]
                                )

                                with columns[j]:

                                    st.image(
                                        image_path,
                                        caption=(
                                            f"FAA Handbook Page "
                                            f"{page_number}"
                                        ),
                                        use_container_width=True
                                    )

                else:

                    st.info(
                        "No selected diagram images were found "
                        "for the retrieved source pages."
                    )


                # --------------------------------------------------
                # 13. DISCLAIMER
                # --------------------------------------------------

                st.caption(
                    "Educational reference only. Always follow "
                    "approved aircraft maintenance documentation "
                    "and qualified aviation professionals."
                )


                # --------------------------------------------------
                # 14. SAVE ASSISTANT RESPONSE
                # --------------------------------------------------

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })


            except Exception as e:

                st.error(
                    f"Error generating answer: {e}"
                )
