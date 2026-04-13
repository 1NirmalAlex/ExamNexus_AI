import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

# --- 1. Initialization & Configuration ---
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

# Configure the Streamlit page
st.set_page_config(page_title="ExamNexus AI", page_icon="🎓", layout="wide")

# --- 2. Custom Modern CSS Injection ---
def inject_custom_css():
    st.markdown("""
        <style>
        .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #e2e8f0;
        }
        h1, h2, h3 { color: #38bdf8 !important; font-family: 'Segoe UI', sans-serif; }
        [data-testid="stSidebar"] {
            background-color: rgba(15, 23, 42, 0.9) !important;
            backdrop-filter: blur(10px);
        }
        /* Gradient Button Styling */
        .stButton>button {
            background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 100%);
            color: white;
            border-radius: 12px;
            font-weight: 600;
            transition: all 0.3s ease;
            width: 100%;
            border: none;
            margin-bottom: 8px; /* Added margin for neat spacing */
        }
        .stButton>button:hover { 
            transform: translateY(-2px); 
            box-shadow: 0 8px 15px rgba(139, 92, 246, 0.3); 
        }
        
        /* Quiz Box Styling */
        .quiz-container {
            background-color: rgba(30, 41, 59, 0.6);
            padding: 20px;
            border-radius: 15px;
            border: 1px solid #38bdf8;
            margin-bottom: 20px;
        }
        </style>
        """, unsafe_allow_html=True)

# --- 3. Core AI Functions ---

def get_pdf_text(pdf_docs):
    """Extracts text from uploaded PDF files."""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            content = page.extract_text()
            if content: text += content
    return text

def get_text_chunks(text):
    """Splits text into manageable chunks."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return text_splitter.split_text(text)

def get_vector_store(text_chunks):
    """Saves text embeddings locally using FAISS."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    """Initializes the Chat Model using the stable model name."""
    prompt_template = """
    You are an expert tutor named 'ExamNexus AI'. 
    Answer the user's request clearly and comprehensively based ONLY on the provided context.
    Use formatting like bullet points, bold text, and numbered lists to make it easy to read.
    If the answer is not in the document, say: "I am sorry, but this information is not in the document."

    Context:\n {context}\n
    User Request: \n{question}\n

    Answer:
    """
    model = ChatGoogleGenerativeAI(model="models/gemini-flash-latest", temperature=0.3, google_api_key=api_key)
    prompt = PromptTemplate.from_template(prompt_template)
    return model, prompt

def process_user_question(user_question):
    """Retrieves answer using the RAG pipeline."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
    if not os.path.exists("faiss_index"):
        raise Exception("Brain not found! Please train the AI first.")
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    model, prompt = get_conversational_chain()
    
    retriever = new_db.as_retriever(search_kwargs={"k": 6})
    chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | model | StrOutputParser()
    return chain.invoke(user_question)

# --- 🧠 Special Real-time Quiz Logic ---

def generate_quiz_json():
    """Generates a set of 5 MCQs in JSON format from the stored PDF data."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
    if not os.path.exists("faiss_index"):
        return None
    
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search("key concepts and definitions", k=4)
    context = " ".join([d.page_content for d in docs])

    quiz_prompt_template = """
    Generate 5 Multiple Choice Questions (MCQs) based on the context below.
    Format the output as a strict JSON array. Each object must have:
    "question": "The question text",
    "options": ["Option 1", "Option 2", "Option 3", "Option 4"],
    "answer": "The exact correct option from the list"

    Context: {context}
    """
    
    prompt = PromptTemplate.from_template(quiz_prompt_template)
    model = ChatGoogleGenerativeAI(model="models/gemini-flash-latest", temperature=0.7, google_api_key=api_key)
    chain = prompt | model | StrOutputParser()
    response = chain.invoke({"context": context[:6000]})
    
    clean_json = response.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(clean_json)
    except json.JSONDecodeError:
        st.error("Failed to generate quiz. Please try again.")
        return None

# --- 4. Main UI Logic ---

def main():
    inject_custom_css()
    st.title("🎓 ExamNexus AI")
    st.caption("Your Modern, AI-Powered Study Companion 🚀")
    st.markdown("---")

    # Initialize Session States
    if "chat_history" not in st.session_state: st.session_state.chat_history = []
    if "quiz_data" not in st.session_state: st.session_state.quiz_data = None
    if "quiz_submitted" not in st.session_state: st.session_state.quiz_submitted = {}
    if "quick_action" not in st.session_state: st.session_state.quick_action = None

    # Sidebar
    with st.sidebar:
        st.header("📂 Knowledge Base")
        pdf_docs = st.file_uploader("Upload Study PDFs", accept_multiple_files=True, type="pdf")
        
        if st.button("🚀 Train ExamNexus AI"):
            if pdf_docs:
                with st.spinner("Processing... 🧠"):
                    raw_text = get_pdf_text(pdf_docs)
                    get_vector_store(get_text_chunks(raw_text))
                    st.success("Training Complete! ✅")
                    st.balloons()
            else: st.warning("Please upload a PDF first.")

        st.markdown("---")
        st.header("⚡ Study Modes")
        
        # --- FIXED UI: Vertical Stacked Buttons for a Neater Look ---
        if st.button("📑 Summarize Document"):
            st.session_state.quick_action = "Provide a comprehensive and structured summary of the main topics in this document."
            
        if st.button("📌 Create Short Notes"):
            st.session_state.quick_action = "Create highly concise, bulleted short notes from this document, focusing on key terms, definitions, and facts for exam revision."

        if st.button("🧠 Deep Explain"):
            st.session_state.quick_action = "Identify the core themes of the document and explain them in a very detailed, easy-to-understand way using simple language."

        st.markdown("<hr style='margin: 15px 0; border-top: 1px solid #334155;'>", unsafe_allow_html=True)
        
        if st.button("📝 Start Real-time Quiz"):
            with st.spinner("Generating Quiz..."):
                st.session_state.quiz_data = generate_quiz_json()
                st.session_state.quiz_submitted = {} 

    # --- Quiz Interface Layout ---
    if st.session_state.quiz_data:
        st.subheader("🔥 Quick Knowledge Check")
        for i, q in enumerate(st.session_state.quiz_data):
            with st.container():
                st.markdown(f"**Q{i+1}: {q['question']}**")
                choice = st.radio(f"Choose your answer for Q{i+1}:", q['options'], key=f"radio_{i}")
                
                if st.button(f"Submit Answer {i+1}", key=f"btn_{i}"):
                    if choice == q['answer']:
                        st.success("✅ Correct! Brilliant.")
                    else:
                        st.error(f"❌ Incorrect. The right answer was: {q['answer']}")
        if st.button("Close Quiz"):
            st.session_state.quiz_data = None
            st.rerun()
        st.markdown("---")

    # --- Standard Chat Interface ---
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]): st.markdown(message["content"])

    # Determine if we are processing a typed query OR a button click
    user_query = st.chat_input("Ask a question about your PDF...")
    
    current_query = None
    if st.session_state.quick_action:
        current_query = st.session_state.quick_action
        st.session_state.quick_action = None 
    elif user_query:
        current_query = user_query

    if current_query:
        display_text = current_query if user_query else f"*(Auto-Prompt)*: {current_query}"
        
        st.session_state.chat_history.append({"role": "user", "content": display_text})
        with st.chat_message("user"): st.markdown(display_text)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing document... 💡"):
                try:
                    response = process_user_question(current_query)
                    st.markdown(response)
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                except Exception as e: st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()