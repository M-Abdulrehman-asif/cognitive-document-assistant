import streamlit as st
import requests
import os
from dotenv import load_dotenv

load_dotenv()


API_BASE_URL = os.getenv("API_BASE_URL")

st.set_page_config(page_title="Cognitive Document Assistant", layout="wide")
st.title("Cognitive Document Assistant")

if 'api_status' not in st.session_state:
    st.session_state.api_status = "unknown"

@st.cache_data(ttl=60)
def check_api_health():
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=10)
        return response.json() if response.status_code == 200 else None
    except:
        return None

health_data = check_api_health()
if health_data:
    st.session_state.api_status = health_data['status']
    st.sidebar.success(f"API Status: {health_data['status']}")
else:
    st.session_state.api_status = "offline"
    st.sidebar.error("API Offline")

if st.session_state.api_status != "healthy":
    st.warning("Backend API is unavailable. Please ensure the FastAPI server is running.")
    if st.button("Retry Health Check"):
        st.rerun()
else:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF or DOCX files",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )

    if uploaded_files and st.button("Process Documents"):
        with st.spinner("Processing documents..."):
            files = [("files", (file.name, file.getvalue(), file.type))
                     for file in uploaded_files]

            try:
                response = requests.post(f"{API_BASE_URL}/upload", files=files)
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"{result['message']} - Processed {result['document_count']} documents")
                else:
                    st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"Connection error: {e}")

    st.header("Query Documents")
    query = st.text_input("Enter your question:")

    if query:
        with st.spinner("Searching for answers..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/query",
                    json={"question": query}
                )
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"**Answer:** {result['answer']}")
                    st.info(f"Processing time: {result['processing_time']}s")
                else:
                    st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"Connection error: {e}")

st.sidebar.header("API Information")
if health_data:
    st.sidebar.write(f"**Qdrant:** {health_data['qdrant_status']}")
    st.sidebar.write(f"**LLM:** {health_data['llm_status']}")
    st.sidebar.write(f"**Version:** {health_data['version']}")