
# 🚀 AI Aircraft Maintenance Knowledge Assistant

An AI-powered RAG application that helps users understand aircraft maintenance information using the FAA Aviation Maintenance Technician Handbook.

## 🌐 Live Demo

[Click Here to Open the Application](https://ai-aircraft-maintenance-rag-zxha4ml5k8zzsek5ozf8o4.streamlit.app/)

## ✨ Key Features

- **FAA Handbook Q&A:** Ask questions about aircraft maintenance.
- **PDF Upload:** Upload PDF documents and ask questions based on their content.
- **Image Analysis:** Upload aircraft images and diagrams to get AI-powered explanations.
- **Web Search:** Search the web for additional information.
- **Hybrid Search:** Combines semantic search and keyword search for better document retrieval.
- **AI Chatbot:** Get answers through an interactive chat interface.

## 🛠️ Technologies Used

- Python
- Streamlit
- LangChain
- Retrieval-Augmented Generation (RAG)
- ChromaDB
- BM25 Retriever
- Hugging Face Embeddings
- Groq API
- PyPDFLoader

## ⚙️ How It Works

1. Load the FAA Aircraft Maintenance Handbook.
2. Split documents into smaller text chunks.
3. Generate embeddings using Hugging Face.
4. Store embeddings in ChromaDB.
5. Retrieve relevant information using Hybrid Search (ChromaDB + BM25).
6. Send retrieved context to the Groq LLM.
7. Generate relevant answers based on the retrieved information.
8. Support uploaded PDFs and selected images for additional analysis.

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Nagaraju681/AI-Aircraft-Maintenance-RAG.git
cd AI-Aircraft-Maintenance-RAG
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Key

Create a `.env` file and add:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep your API key private. Never upload your `.env` file to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

## 📖 How to Use

1. Open the application.
2. Enter an aircraft maintenance question.
3. Click the **+** button to upload PDFs or images.
4. Click **Process uploaded files**.
5. Select uploaded images when you want image analysis.
6. Ask questions and get AI-generated answers.
7. Enable Web Search when you need online information.

## 🎯 Project Objective

The main objective of this project is to make aircraft maintenance information easier to access and understand using Generative AI and Retrieval-Augmented Generation.

## 🙏 Acknowledgements

Special thanks to my mentor and trainer for their guidance and support.

Thanks to **Innomatics Research Labs** for providing this learning opportunity.

---

⭐ If you find this project interesting, feel free to explore the repository!

#GenerativeAI #RAG #AircraftMaintenance #Python #LangChain #Streamlit
