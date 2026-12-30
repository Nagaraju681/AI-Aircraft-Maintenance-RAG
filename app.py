import os
import base64
import tempfile
import uuid
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from groq import Groq
from ddgs import DDGS

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# =========================================================
# 1. PAGE CONFIGURATION + STYLING
# =========================================================
st.set_page_config(
    page_title="AI Aircraft Maintenance Assistant",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #f3f7ff 0%, #ffffff 62%, #f5f8ff 100%); }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1450px; padding-top: 1.3rem; padding-bottom: 1.5rem; }
    .brand-row { display:flex; align-items:center; gap:18px; margin-bottom:18px; }
    .brand-icon { width:76px; height:76px; border-radius:50%; background:#e4efff; display:flex; align-items:center; justify-content:center; font-size:42px; }
    .brand-title { color:#102d70; font-size:clamp(25px,3vw,42px); font-weight:800; line-height:1.12; }
    .brand-subtitle { color:#273b70; font-size:18px; margin-top:7px; }
    .status-pill { margin-left:auto; white-space:nowrap; border:1px solid #d5e2f7; background:#fff; padding:10px 17px; border-radius:30px; color:#18366f; font-weight:600; }
    .hero { min-height:175px; border-radius:20px; padding:30px 34px; display:flex; align-items:center; justify-content:space-between; gap:20px; background:linear-gradient(105deg,#b9dcff 0%,#80b9f5 48%,#c7e1ff 100%); border:1px solid #9dc6ff; margin:12px 0 28px 0; }
    .hero-plane { font-size:86px; filter:drop-shadow(0 8px 5px #5c83aa55); }
    .hero-text { color:#092c70; font-size:clamp(24px,3vw,38px); font-weight:800; font-style:italic; text-align:right; max-width:520px; }
    .suggestion-title { color:#244477; font-size:14px; font-weight:700; margin:4px 0 10px 3px; }
    div.stButton > button { border-radius:16px; border:1px solid #c7d9ff; background:#edf4ff; color:#102f70; min-height:62px; font-weight:600; }
    div.stButton > button:hover { border-color:#6da4ff; color:#0759db; }
    [data-testid="stPopover"] button { border-radius:50%; }
    .chat-hint { text-align:center; color:#60708e; font-size:14px; margin:18px 0 8px; }
    [data-testid="stChatMessage"] { background:#fff; border:1px solid #e5ebf5; border-radius:16px; padding:12px 16px; }
    [data-testid="stChatInput"] textarea { border-radius:24px !important; }
    .small-note { color:#64748b; font-size:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

load_dotenv()
try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY"))
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

PDF_PATH = "data/amtg_handbook.pdf"
DB_PATH = "data/aircraft_chroma_db"
DIAGRAM_PATH = "data/selected_diagrams"
TEXT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"


# =========================================================
# 2. HEADER
# =========================================================
st.markdown(
    """
    <div class="brand-row">
      <div class="brand-icon">✈️</div>
      <div>
        <div class="brand-title">AI Aircraft Maintenance Knowledge Assistant</div>
        <div class="brand-subtitle">Hybrid RAG | ChromaDB | BM25 | Groq AI | FAA Handbook</div>
      </div>
      <div class="status-pill">🟢 System Ready</div>
    </div>
    <div class="hero">
      <div class="hero-plane">✈️</div>
      <div class="hero-text">Ask anything about<br>aircraft maintenance...</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. CHECK REQUIRED FILES + API KEY
# =========================================================
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing. Add it to your local .env file or Streamlit Cloud Secrets.")
    st.stop()
if not os.path.isfile(PDF_PATH):
    st.error(f"FAA Handbook not found: {PDF_PATH}")
    st.stop()
if not os.path.isdir(DB_PATH):
    st.error(f"ChromaDB not found: {DB_PATH}")
    st.stop()
if not os.path.isdir(DIAGRAM_PATH):
    st.error(f"Diagram folder not found: {DIAGRAM_PATH}")
    st.stop()


# =========================================================
# 4. LOAD BASE FAA HYBRID RAG
# =========================================================
@st.cache_resource(show_spinner=False)
def load_rag_system(api_key):
    docs = PyPDFLoader(PDF_PATH).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings_model,
        collection_name="aircraft_maintenance",
    )
    vector_retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 4
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever], weights=[0.5, 0.5]
    )
    text_llm = ChatGroq(model=TEXT_MODEL, groq_api_key=api_key, temperature=0)
    answer_prompt = ChatPromptTemplate.from_template("""
You are an educational aircraft maintenance knowledge assistant.
Use the supplied FAA handbook, uploaded document, and web-search context where provided.
Do not invent technical specifications, maintenance procedures, or safety instructions.
Clearly distinguish handbook information from web information.
If the supplied sources do not contain the answer, say so.
Include source names and page numbers when available.

CONTEXT:
{context}

QUESTION:
{question}

Give a clear, structured answer. For real maintenance work, remind the user to follow current approved aircraft maintenance data.
""")
    return hybrid_retriever, vector_retriever, bm25_retriever, embeddings_model, text_llm, answer_prompt

try:
    with st.spinner("Loading FAA Aircraft Maintenance RAG system..."):
        base_hybrid_retriever, base_vector_retriever, base_bm25_retriever, embeddings, llm, prompt = load_rag_system(GROQ_API_KEY)
except Exception as exc:
    st.error(f"RAG loading failed: {exc}")
    st.stop()


# =========================================================
# 5. SESSION STATE
# =========================================================
for key, default in {
    "messages": [],
    "uploaded_retriever": None,
    "uploaded_images": [],
    "uploaded_pdf_names": [],
    "search_web": False,
    "search_docs": True,
    "selected_image_names": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def process_uploaded_files(files):
    pdf_documents, image_records, pdf_names = [], [], []
    for file in files:
        name = file.name
        raw = file.getvalue()
        if name.lower().endswith(".pdf"):
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
                    temp.write(raw)
                    temp_path = temp.name
                loaded = PyPDFLoader(temp_path).load()
                for doc in loaded:
                    doc.metadata["source"] = f"Uploaded: {name}"
                pdf_documents.extend(loaded)
                pdf_names.append(name)
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
        else:
            # Validate that the file is a readable image before keeping it.
            Image.open(BytesIO(raw)).verify()
            image_records.append({"name": name, "bytes": raw, "mime": file.type})

    if pdf_documents:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(pdf_documents)
        uploaded_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=f"uploads_{uuid.uuid4().hex}",
        )
        uploaded_vector = uploaded_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
        uploaded_bm25 = BM25Retriever.from_documents(chunks)
        uploaded_bm25.k = 4
        st.session_state.uploaded_retriever = EnsembleRetriever(
            retrievers=[base_vector_retriever, base_bm25_retriever, uploaded_vector, uploaded_bm25],
            weights=[0.25, 0.25, 0.25, 0.25],
        )
    st.session_state.uploaded_images = image_records
    st.session_state.uploaded_pdf_names = pdf_names
    st.session_state.selected_image_names = []


def prepare_image(image_bytes):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image.thumbnail((2000, 2000))
    output = BytesIO()
    image.save(output, format="JPEG", quality=90)
    return base64.b64encode(output.getvalue()).decode("utf-8")


def answer_with_images(question, context, selected_images):
    client = Groq(api_key=GROQ_API_KEY)
    content = [{
        "type": "text",
        "text": (
            "You are an educational aircraft maintenance assistant. Use the supplied document context and visible image details. "
            "Do not guess unclear labels, specifications, or maintenance procedures. If uncertain, say so. "
            f"\nDOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}"
        ),
    }]
    for record in selected_images:
        encoded = prepare_image(record["bytes"])
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
    result = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_completion_tokens=2048,
    )
    return result.choices[0].message.content


def search_the_web(query):
    results = DDGS().text(query, max_results=5)
    lines = []
    for item in results or []:
        title = item.get("title", "Web result")
        body = item.get("body", "")
        url = item.get("href", "")
        lines.append(f"Title: {title}\nSummary: {body}\nURL: {url}")
    return "\n\n".join(lines), results or []


# =========================================================
# 6. QUICK PROMPT SUGGESTIONS
# =========================================================
st.markdown('<div class="suggestion-title">TRY ASKING</div>', unsafe_allow_html=True)
suggestions = [
    "Explain aircraft engine maintenance",
    "Show landing gear system information",
    "Find FAA handbook procedures",
    "Explain aircraft troubleshooting basics",
]
cols = st.columns(4)
for col, suggestion in zip(cols, suggestions):
    with col:
        if st.button(suggestion, use_container_width=True, key=f"suggest_{suggestion}"):
            st.session_state.pending_question = suggestion


# =========================================================
# 7. CHAT HISTORY
# =========================================================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =========================================================
# 8. CHAT INPUT + PLUS MENU
# =========================================================
st.markdown('<div class="chat-hint">Your aircraft maintenance knowledge assistant</div>', unsafe_allow_html=True)
left, middle, right = st.columns([0.8, 8.5, 0.9], vertical_alignment="bottom")

with left:
    with st.popover("＋", use_container_width=True):
        st.markdown("### Add to your chat")
        st.markdown("**Search**")
        st.checkbox("📚 Search FAA Handbook and uploaded PDFs", key="search_docs")
        st.checkbox("🌐 Search the Web", key="search_web")
        st.caption("Select a search source, then ask your question.")
        st.divider()
        st.markdown("**Upload**")
        menu_files = st.file_uploader(
            "Upload PDFs and images",
            type=["pdf", "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="menu_uploads",
        )
        if st.button("Process uploaded files", use_container_width=True, key="process_menu_uploads"):
            if not menu_files:
                st.warning("Choose at least one PDF or image first.")
            else:
                try:
                    with st.spinner("Processing your files..."):
                        process_uploaded_files(menu_files)
                    st.success("Your files are ready to use in chat.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"File processing failed: {exc}")
        if st.session_state.uploaded_pdf_names or st.session_state.uploaded_images:
            st.divider()
            st.markdown("**Processed files**")
            for name in st.session_state.uploaded_pdf_names:
                st.caption(f"📄 {name}")
            for record in st.session_state.uploaded_images:
                st.caption(f"🖼️ {record['name']}")
            image_options = [record["name"] for record in st.session_state.uploaded_images]
            if image_options:
                st.multiselect(
                    "Choose up to 3 images to include",
                    options=image_options,
                    key="selected_image_names",
                )
                if len(st.session_state.selected_image_names) > 3:
                    st.warning("Select no more than 3 images.")

with middle:
    with st.form("chat_form", clear_on_submit=True, border=False):
        input_col, send_col = st.columns([8.5, 1.2], vertical_alignment="bottom")
        with input_col:
            typed_question = st.text_input(
                "Ask a question",
                placeholder="Ask a question about aircraft maintenance...",
                label_visibility="collapsed",
            )
        with send_col:
            submitted = st.form_submit_button("➤", use_container_width=True)

with right:
    st.markdown("<div style='height:1px'></div>", unsafe_allow_html=True)
    st.caption("✈️")

question = None
if st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")
elif submitted and typed_question.strip():
    question = typed_question.strip()


# =========================================================
# 9. ANSWER QUESTION
# =========================================================
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your selected sources and preparing an answer..."):
            try:
                context_parts = []
                retrieved_docs = []
                selected_images = [
                    record for record in st.session_state.uploaded_images
                    if record["name"] in st.session_state.selected_image_names
                ][:3]

                # Search the FAA handbook and uploaded PDFs when selected.
                if st.session_state.search_docs:
                    retriever = st.session_state.uploaded_retriever or base_hybrid_retriever
                    retrieved_docs = retriever.invoke(question)
                    for doc in retrieved_docs:
                        source = doc.metadata.get("source", "Unknown document")
                        page = doc.metadata.get("page")
                        page_label = f", page {page + 1}" if isinstance(page, int) else ""
                        context_parts.append(f"Source: {source}{page_label}\n{doc.page_content}")

                web_results = []
                if st.session_state.search_web:
                    web_context, web_results = search_the_web(question)
                    if web_context:
                        context_parts.append("WEB SEARCH RESULTS (verify against approved aviation manuals):\n" + web_context)

                if not context_parts and not selected_images:
                    context_parts.append("No external search was selected. Use the FAA handbook as the default reference.")
                    retrieved_docs = base_hybrid_retriever.invoke(question)
                    for doc in retrieved_docs:
                        context_parts.append(doc.page_content)

                full_context = "\n\n---\n\n".join(context_parts) or "No document context provided."

                if selected_images:
                    answer = answer_with_images(question, full_context, selected_images)
                else:
                    answer = llm.invoke(prompt.format(context=full_context, question=question)).content

                st.markdown(answer)

                if retrieved_docs:
                    source_map = {}
                    for doc in retrieved_docs:
                        source = doc.metadata.get("source", "Unknown document")
                        page = doc.metadata.get("page")
                        if page is not None:
                            source_map.setdefault(source, set()).add(page + 1)
                    if source_map:
                        st.markdown("#### 📚 Document sources")
                        for source, pages in source_map.items():
                            label = "FAA Maintenance Handbook" if source == PDF_PATH else os.path.basename(source)
                            st.write(f"**{label}** — Pages: {', '.join(map(str, sorted(pages)))}")

                    faa_pages = set()
                    for source, pages in source_map.items():
                        if source == PDF_PATH or ("amtg_handbook.pdf" in source and not source.startswith("Uploaded:")):
                            faa_pages.update(pages)
                    diagram_pages = []
                    for page_number in sorted(faa_pages):
                        image_path = os.path.join(DIAGRAM_PATH, f"page_{page_number}.png")
                        if os.path.isfile(image_path):
                            diagram_pages.append((page_number, image_path))
                    if diagram_pages:
                        st.markdown("#### ✈️ Relevant FAA handbook diagrams")
                        diagram_cols = st.columns(2)
                        for index, (page_number, image_path) in enumerate(diagram_pages):
                            with diagram_cols[index % 2]:
                                st.image(image_path, caption=f"FAA Handbook Page {page_number}", use_container_width=True)

                if web_results:
                    st.markdown("#### 🌐 Web search sources")
                    for item in web_results:
                        title = item.get("title", "Web result")
                        url = item.get("href", "")
                        if url:
                            st.markdown(f"- [{title}]({url})")

                if selected_images:
                    st.markdown("#### 🖼️ Images included")
                    image_cols = st.columns(min(3, len(selected_images)))
                    for index, record in enumerate(selected_images):
                        with image_cols[index]:
                            st.image(record["bytes"], caption=record["name"], use_container_width=True)

                st.caption("Educational reference only. Always follow current approved aircraft maintenance documentation and qualified aviation professionals.")
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:
                error_text = f"I couldn't complete that request: {exc}"
                st.error(error_text)
                st.session_state.messages.append({"role": "assistant", "content": error_text})
