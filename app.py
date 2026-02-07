import streamlit as st
from rag_pipeline import (
    load_embedding_model,
    load_llm,
    extract_text_from_pdfs,
    chunk_text,
    create_vector_store,
    generate_answer
)

st.set_page_config(page_title="Srirama IntelliDocs", layout="wide")

# -----------------------------
# Custom UI Styling
# -----------------------------
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #f5f5f5, #e6e6e6);
        color: #333333;
        font-family: 'Segoe UI', sans-serif;
    }

    /* Headings */
    h1, h2, h3 {
        color: #ff4da6;
        text-align: center;
    }

    /* Input label (Ask a question text) */
    label {
        color: black !important;
        font-weight: 600;
    }

    /* Text input box */
    .stTextInput>div>div>input {
        background-color: #ffffff;
        color: #333333;
        border-radius: 12px;
        padding: 10px;
        border: 2px solid #ff99cc;
    }

    /* Upload card */
    .stFileUploader {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 15px;
        border: 1px solid #dddddd;
    }

    /* Browse files button */
    div[data-testid="stFileUploader"] button {
        background-color: white !important;
        color: black !important;
        border: 2px solid #cccccc !important;
        border-radius: 20px !important;
        font-weight: 600 !important;
        padding: 6px 16px !important;
    }

    /* Browse button hover */
    div[data-testid="stFileUploader"] button:hover {
        background-color: #ffe6f2 !important;
        color: black !important;
        border: 2px solid #ff99cc !important;
    }

    /* Success message box (pink) */
    div[data-testid="stAlert"] {
        background-color: #ffe6f2 !important;
        border: 1px solid #ffb3d9 !important;
        border-radius: 10px !important;
        padding: 12px !important;
    }

    /* Success message text */
    div[data-testid="stAlert"] p {
        color: #cc0066 !important;
        font-weight: 600;
    }

    </style>
""", unsafe_allow_html=True)




st.title("🚀𝑺𝒓𝒊𝒓𝒂𝒎𝒂 𝑰𝒏𝒕𝒆𝒍𝒍𝒊𝑫𝒐𝒄𝒔")
st.write("Loading AI models... please wait ⏳")


# Load models once
embed_model = load_embedding_model()
llm = load_llm()

uploaded_files = st.file_uploader("📂 Upload PDF documents", type="pdf", accept_multiple_files=True)

if uploaded_files:
    with st.spinner("Processing documents..."):
        text = extract_text_from_pdfs(uploaded_files)
        chunks = chunk_text(text)
        index, _ = create_vector_store(chunks, embed_model)

    st.success("Documents processed! Ask your question below.")

    question = st.text_input("💬 Ask a question from the uploaded documents")

    if question:
        with st.spinner("Generating answer..."):
            answer = generate_answer(question, chunks, index, embed_model, llm)

        st.markdown("### 🤖 Answer")
        st.write(answer)
