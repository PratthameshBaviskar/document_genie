# 📘 Document Genie – RAG-based AI Chatbot

**Document Genie** is an intelligent PDF question-answering chatbot built using the **Retrieval-Augmented Generation (RAG)** framework with **Google's Gemini-Pro** model. Users can upload PDFs and ask questions directly from the document content.

---

## 💡 Features

✅ Upload and parse multiple PDF documents  
✅ Chunk and embed text using GoogleGenerativeAI  
✅ Store embeddings using FAISS for fast semantic search  
✅ Ask any question and get a contextual answer from Gemini-Pro  
✅ Built using LangChain, Streamlit, and Gemini Pro

---

## 🧠 Tech Stack

| Component       | Tool / Framework           |
|----------------|-----------------------------|
| UI             | Streamlit                   |
| Language Model | Gemini-Pro (via LangChain)  |
| Embeddings     | GoogleGenerativeAI          |
| Vector Store   | FAISS                       |
| Backend        | Python                      |

---

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/PratthameshBaviskar/document-genie.git
cd document-genie
