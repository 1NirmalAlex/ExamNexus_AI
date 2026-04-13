<div align="center">
  
  # 🎓 ExamNexus AI 
  ### *Your Modern, Cyberpunk-Themed AI Study Companion*

  <img width="1376" height="768" alt="examnexus" src="https://github.com/user-attachments/assets/3537b85d-4a67-4f1d-a31b-feec734c9c2c" />


  ![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
  ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
  ![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)
  ![Google Gemini](https://img.shields.io/badge/Google%20Gemini-8E75B2?style=for-the-badge&logo=google&logoColor=white)
  ![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-orange?style=for-the-badge)

  <p align="center">
    <b>ExamNexus AI</b> is an advanced Retrieval-Augmented Generation (RAG) application designed to revolutionize the way students interact with their study materials. By blending state-of-the-art LLMs with a stunning Cyberpunk Glassmorphism UI, studying becomes not just easier, but visually immersive.
  </p>
</div>

---

## 📸 Sneak Peek

*(Hey! Put a screenshot of your beautiful Neon UI here. You can drag and drop an image into GitHub to get the link)*
---

## ✨ Unmatched Study Features

Our platform goes beyond standard chatbots by offering one-click "Study Modes" tailored for exam preparation:

| Feature | Description |
| :--- | :--- |
| 📑 **Smart Summarizer** | Instantly generates structured, easy-to-read summaries from lengthy PDF documents. |
| 📝 **Real-time Interactive Quiz** | Automatically generates JSON-based MCQs from your document and lets you take the quiz directly on the UI with instant feedback. |
| 📌 **Flashcard/Short Notes** | Extracts key definitions, formulas, and facts into digestible bullet points for last-minute revisions. |
| 🧠 **Deep Explain Mode** | Simplifies complex topics using root-cause analysis and easy-to-understand analogies. |
| 💬 **Contextual Q&A** | A persistent chat interface where the AI acts as your personal tutor, answering questions strictly based on the uploaded material. |

---

## 🏗️ How It Works (The Architecture)

ExamNexus AI uses a sophisticated **RAG (Retrieval-Augmented Generation)** pipeline to ensure accurate, hallucination-free answers:

1. **Document Ingestion:** Uses `PyPDF2` to read and extract raw text from multiple uploaded PDFs.
2. **Text Chunking:** The `RecursiveCharacterTextSplitter` breaks down massive texts into manageable 10,000-character chunks with overlaps to preserve context.
3. **Vector Embeddings:** Transforms chunks into numerical vectors using Google's `gemini-embedding-001` model.
4. **Knowledge Base (FAISS):** Vectors are indexed and stored locally using Meta's `FAISS` library for lightning-fast similarity searches.
5. **Generation:** When a user queries, the system fetches the top `k=6` most relevant document chunks and passes them to the `gemini-1.5-flash` model via an LCEL (LangChain Expression Language) pipeline to generate a precise answer.

---

## 💻 Tech Stack

* **Frontend:** Streamlit (Custom CSS with Glassmorphism, CSS Animations, and Cyberpunk Neon accents)
* **Backend Framework:** LangChain & LangChain Core
* **Large Language Model (LLM):** Google Gemini 1.5 Flash API
* **Embedding Model:** Google Generative AI Embeddings
* **Vector Store:** FAISS (Facebook AI Similarity Search)
* **Environment Management:** `python-dotenv`

---

## 🚀 Step-by-Step Installation

Want to run this locally? Follow these steps:

### 1. Clone the Repository
     ```bash
     git clone [https://github.com/YOUR_USERNAME/ExamNexus_AI.git](https://github.com/YOUR_USERNAME/ExamNexus_AI.git)
     cd ExamNexus_AI

### 2. Create a Virtual Environment (Recommended)
    ```bash
    conda create -n nexus_env python=3.10 -y
    conda activate nexus_env

### 3. Install Required Dependencies
    ```bash
    pip install -r requirements.txt

### 4. Setup Environment Variables
Create a file named .env in the root directory of the project and securely add your Google API Key:

    ```bash
    GOOGLE_API_KEY="your_google_api_key_here"
(Get your free API key from Google AI Studio)

### 5. Launch the Application
    ```bash
    streamlit run app.py
The app will automatically open in your default browser at http://localhost:8501/.


📂 Project Structure

ExamNexus_AI/
│
├── app.py                  # The main Streamlit application & Core Logic
├── requirements.txt        # Python dependencies
├── .env                    # Secret API keys (DO NOT UPLOAD TO GITHUB)
├── .gitignore              # Files ignored by git
├── README.md               # Project documentation
│
└── faiss_index/            # Locally generated Vector Database folder (Auto-created)
    ├── index.faiss
    └── index.pkl

    
### 🗺️ Future Roadmap
    [ ] Implement Cohere Reranker for higher retrieval accuracy.

    [ ] Add support for Docx, PPTX, and Image (OCR) uploads.

    [ ] Implement user authentication and personal chat histories.

    [ ] Export generated quizzes to PDF or Notion.


👨‍💻 Developed By
Umesh Alexander Passionate about AI, EdTech, and building modern web applications.
If you found this project helpful, don't forget to leave a ⭐ on the repository!

