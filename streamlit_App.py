import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains.question_answering import load_qa_chain
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="langchain")

# =========================== 🎨 PAGE CONFIG ===========================
st.set_page_config(
    page_title="Document Genie",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================== 🌈 CUSTOM CSS ===========================
st.markdown("""
    <style>
        /* Background and text colors */
        .stApp {
            background-color: #f5f7fa;
            font-family: 'Poppins', sans-serif;
        }
        h1, h2, h3 {
            color: #2c3e50;
        }
        /* Sidebar design */
        [data-testid="stSidebar"] {
            background-color: #e8eef5;
        }
        /* Custom answer box */
        .answer-box {
            background-color: white;
            padding: 1.2rem;
            border-radius: 12px;
            box-shadow: 0px 3px 10px rgba(0,0,0,0.1);
            border-left: 5px solid #3498db;
            margin-top: 1rem;
            line-height: 1.6;
        }
        /* Success message */
        .stSuccess {
            background-color: #d4edda;
        }
        /* Center content */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
    </style>
""", unsafe_allow_html=True)

# =========================== 🧠 HEADER ===========================
st.markdown("""
<div style="text-align: center;">
    <h1>📄 Document Genie</h1>
    <p style="font-size:1.1rem; color:#555;">
        Ask intelligent questions and get answers directly from your PDFs.  
        <b>Powered by Local HuggingFace Models</b> 💡
    </p>
</div>
""", unsafe_allow_html=True)

# =========================== ⚙️ FUNCTIONS ===========================
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        reader = PdfReader(pdf)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content
    return text

def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_text(text)

def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
    vectorstore.save_local("faiss_index")

def get_qa_chain():
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
        Answer the question using the context below. Be structured and concise.
        If the answer is not found, say "Answer not available in the provided context."

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )
    qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-small")
    llm = HuggingFacePipeline(pipeline=qa_pipeline)
    return load_qa_chain(llm, chain_type="stuff", prompt=prompt)

def answer_question(question):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = vectorstore.similarity_search(question)
    chain = get_qa_chain()
    return chain.run(input_documents=docs, question=question)

# =========================== 🧭 SIDEBAR ===========================
st.sidebar.title("📂 Upload PDFs")
uploaded_files = st.sidebar.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

if st.sidebar.button("🧠 Process Documents"):
    if uploaded_files:
        with st.spinner("Processing your documents... Please wait."):
            raw_text = get_pdf_text(uploaded_files)
            chunks = get_text_chunks(raw_text)
            create_vector_store(chunks)
            st.sidebar.success("✅ Documents processed successfully!")
    else:
        st.sidebar.error("Please upload at least one PDF file.")

# =========================== 💬 MAIN AREA ===========================
st.markdown("---")
question = st.text_input("💬 Ask a question about your documents:")

if question:
    with st.spinner("Thinking..."):
        try:
            answer = answer_question(question)
            # Display answer in a styled box
            st.markdown(f"""
            <div class="answer-box">
                <b>📘 Answer:</b><br>
                {answer.replace('\n', '<br>')}
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"❌ Error: {e}")
