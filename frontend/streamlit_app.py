import streamlit as st
import requests
import json
from typing import List, Dict
import time

# Configuration - Get from environment or use default
API_BASE_URL = "http://localhost:8000/api/v1"


def init_session_state():
    """Initialize session state variables"""
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = False
    if 'available_models' not in st.session_state:
        st.session_state.available_models = {}
    if 'selected_llm' not in st.session_state:
        st.session_state.selected_llm = None
    if 'selected_embedding' not in st.session_state:
        st.session_state.selected_embedding = None
    if 'last_health_check' not in st.session_state:
        st.session_state.last_health_check = None


def load_available_models():
    """Load available models from API"""
    try:
        response = requests.get(f"{API_BASE_URL}/models", timeout=10)
        if response.status_code == 200:
            st.session_state.available_models = response.json()
            st.session_state.models_loaded = True
            st.success("✅ Models loaded successfully!")
            return True
        else:
            st.error(f"❌ Failed to load models: {response.status_code}")
            return False
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        return False


def check_health():
    """Check system health"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            st.session_state.last_health_check = health_data
            return health_data
        else:
            return None
    except Exception as e:
        st.error(f"Health check failed: {str(e)}")
        return None


def process_documents(uploaded_files, embedding_provider):
    """Process uploaded documents"""
    if not uploaded_files:
        st.warning("Please select files to upload")
        return False

    with st.spinner("🔄 Processing documents..."):
        files = [("files", (file.name, file.getvalue(), file.type)) for file in uploaded_files]

        try:
            response = requests.post(
                f"{API_BASE_URL}/upload",
                files=files,
                params={"embedding_provider": embedding_provider},
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                st.success(f"✅ Processed {result['document_count']} documents successfully!")
                st.info(f"Embedding model used: {result.get('embedding_provider', 'default')}")
                return True
            else:
                st.error(f"❌ Error processing documents: {response.text}")
                return False
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            return False


def send_query(question, llm_provider, embedding_provider):
    """Send query to the API"""
    try:
        payload = {
            "question": question,
            "llm_provider": llm_provider,
            "embedding_provider": embedding_provider
        }

        response = requests.post(
            f"{API_BASE_URL}/query",
            json=payload,
            timeout=60
        )

        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Query failed: {response.text}")
            return None
    except Exception as e:
        st.error(f"Query error: {str(e)}")
        return None


def main():
    st.set_page_config(
        page_title="Cognitive Document Assistant",
        page_icon="📚",
        layout="wide"
    )

    st.title("📚 Cognitive Document Assistant")
    st.markdown("Advanced RAG system with multiple LLM and embedding providers")

    # Initialize session state
    init_session_state()

    # Auto-load models on startup
    if not st.session_state.models_loaded:
        with st.spinner("Loading available models..."):
            load_available_models()

    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Health status
        if st.button("🩺 Check System Health"):
            health_data = check_health()
            if health_data:
                status_emoji = "✅" if health_data["status"] == "healthy" else "⚠️"
                st.success(f"{status_emoji} System Status: {health_data['status']}")

                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Qdrant:** {health_data['qdrant_status']}")
                    st.write(f"**LLM:** {health_data['llm_status']}")
                with col2:
                    st.write(f"**Embedding:** {health_data['embedding_status']}")
                    st.write(f"**Version:** {health_data['version']}")
            else:
                st.error("❌ Unable to connect to API")

        st.markdown("---")
        st.subheader("🤖 Model Selection")

        # LLM Provider Selection
        if st.session_state.models_loaded:
            llm_providers = st.session_state.available_models.get('llm_providers', [])
            if llm_providers:
                selected_llm = st.selectbox(
                    "**LLM Provider**",
                    options=llm_providers,
                    index=0,
                    help="Select the language model provider for generating answers"
                )
                st.session_state.selected_llm = selected_llm
            else:
                st.warning("No LLM providers available")
                selected_llm = None
        else:
            st.error("Models not loaded. Please check API connection.")
            selected_llm = None

        # Embedding Provider Selection
        if st.session_state.models_loaded:
            embedding_providers = st.session_state.available_models.get('embedding_providers', [])
            if embedding_providers:
                selected_embedding = st.selectbox(
                    "**Embedding Provider**",
                    options=embedding_providers,
                    index=0,
                    help="Select the embedding model for document processing and retrieval"
                )
                st.session_state.selected_embedding = selected_embedding
            else:
                st.warning("No embedding providers available")
                selected_embedding = None
        else:
            selected_embedding = None

        # Show current selections
        if selected_llm and selected_embedding:
            st.info(f"""
            **Current Configuration:**
            - **LLM:** {selected_llm}
            - **Embedding:** {selected_embedding}
            """)

        st.markdown("---")
        st.subheader("📄 Document Upload")

        # Document type selection
        doc_types = st.session_state.available_models.get('document_types', ['pdf', 'docx', 'txt'])
        selected_doc_types = st.multiselect(
            "**Supported Document Types**",
            options=doc_types,
            default=doc_types[:2],  # Default to first two types
            help="Select document types you want to upload"
        )

        # File uploader
        uploaded_files = st.file_uploader(
            "**Upload Documents**",
            type=selected_doc_types,
            accept_multiple_files=True,
            help="Upload documents to process and query against"
        )

        if uploaded_files and selected_embedding:
            if st.button("🚀 Process Documents", type="primary"):
                process_documents(uploaded_files, selected_embedding)

    # Main content area
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "🔍 Debug", "📊 System Info"])

    with tab1:
        st.header("💬 Chat with Documents")

        if not st.session_state.selected_llm or not st.session_state.selected_embedding:
            st.warning("⚠️ Please select both LLM and Embedding providers in the sidebar to start chatting.")
        else:
            # Display current model info
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"**LLM:** {st.session_state.selected_llm}")
            with col2:
                st.info(f"**Embedding:** {st.session_state.selected_embedding}")

            # Initialize chat history
            if "messages" not in st.session_state:
                st.session_state.messages = []

            # Display chat messages from history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

                    # Show metadata for assistant messages
                    if message["role"] == "assistant" and "metadata" in message:
                        with st.expander("📊 Response Details"):
                            metadata = message["metadata"]
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("⏱️ Processing Time", f"{metadata.get('processing_time', 0)}s")
                            with col2:
                                st.metric("📄 Documents Used", metadata.get('documents_used', 0))
                            with col3:
                                st.metric("🎯 Confidence", f"{metadata.get('confidence', 0):.2f}")

                            if metadata.get('sources'):
                                st.write("**Sources:**")
                                for source in metadata['sources']:
                                    st.write(f"• {source}")

            # Chat input
            if prompt := st.chat_input("💭 Ask a question about your documents..."):
                # Add user message to chat history
                st.session_state.messages.append({"role": "user", "content": prompt})

                # Display user message
                with st.chat_message("user"):
                    st.markdown(prompt)

                # Get assistant response
                with st.chat_message("assistant"):
                    with st.spinner("🤔 Thinking..."):
                        result = send_query(
                            prompt,
                            st.session_state.selected_llm,
                            st.session_state.selected_embedding
                        )

                        if result:
                            # Display answer
                            st.markdown(result["answer"])

                            # Display detailed information
                            with st.expander("📊 Response Details"):
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("⏱️ Processing Time", f"{result['processing_time']}s")
                                with col2:
                                    st.metric("📄 Documents Used", result["documents_used"])
                                with col3:
                                    st.metric("🎯 Confidence", f"{result['confidence']:.2f}")

                                if result.get('sources'):
                                    st.subheader("📚 Sources")
                                    for source in result['sources']:
                                        st.write(f"• {source}")

                                if result.get('reasoning_chain'):
                                    st.subheader("🔍 Reasoning Chain")
                                    for i, step in enumerate(result['reasoning_chain'], 1):
                                        st.write(f"{i}. {step}")

                                st.subheader("⚙️ Model Info")
                                st.write(f"**LLM:** {result.get('llm_provider', 'default')}")
                                st.write(f"**Embedding:** {result.get('embedding_provider', 'default')}")

                            # Add assistant message to chat history with metadata
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": result["answer"],
                                "metadata": result
                            })
                        else:
                            st.error("❌ Failed to get response from the assistant")

                        # Auto-scroll to bottom
                        st.rerun()

    with tab2:
        st.header("🔍 Debug Mode")
        st.info("Use this mode to see the complete reasoning process and raw API responses")

        if st.session_state.selected_llm and st.session_state.selected_embedding:
            debug_question = st.text_input("Enter question for debug analysis:")

            if st.button("🔬 Run Debug Query") and debug_question:
                with st.spinner("🔍 Analyzing query execution..."):
                    try:
                        response = requests.post(
                            f"{API_BASE_URL}/query/debug",
                            json={
                                "question": debug_question,
                                "llm_provider": st.session_state.selected_llm,
                                "embedding_provider": st.session_state.selected_embedding
                            },
                            timeout=60
                        )

                        if response.status_code == 200:
                            result = response.json()

                            # Display in expandable sections
                            with st.expander("📋 Full Response JSON", expanded=False):
                                st.json(result)

                            if "answer" in result:
                                st.subheader("💬 Answer")
                                st.write(result["answer"])

                            if "reasoning_chain" in result:
                                st.subheader("🔍 Reasoning Chain")
                                for i, step in enumerate(result["reasoning_chain"], 1):
                                    st.write(f"{i}. {step}")

                            if "sources" in result:
                                st.subheader("📚 Sources")
                                for source in result["sources"]:
                                    st.write(f"• {source}")

                            # Show performance metrics
                            if "processing_time" in result:
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("⏱️ Processing Time", f"{result['processing_time']}s")
                                with col2:
                                    st.metric("📄 Documents Used", result.get('documents_used', 0))
                                with col3:
                                    st.metric("🎯 Confidence", f"{result.get('confidence', 0):.2f}")
                        else:
                            st.error(f"❌ Debug query failed: {response.text}")
                    except Exception as e:
                        st.error(f"❌ Error in debug query: {str(e)}")
        else:
            st.warning("⚠️ Please select LLM and Embedding providers in the sidebar")

    with tab3:
        st.header("📊 System Information")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🛠️ Available Models")
            if st.session_state.models_loaded:
                st.success("✅ Models configuration loaded")

                st.write("**🤖 Available LLM Providers:**")
                llm_providers = st.session_state.available_models.get('llm_providers', [])
                for provider in llm_providers:
                    st.write(f"• {provider}")

                st.write("**🔤 Available Embedding Providers:**")
                embedding_providers = st.session_state.available_models.get('embedding_providers', [])
                for provider in embedding_providers:
                    st.write(f"• {provider}")

                st.write("**📄 Supported Document Types:**")
                doc_types = st.session_state.available_models.get('document_types', [])
                for doc_type in doc_types:
                    st.write(f"• {doc_type}")
            else:
                st.error("❌ Models not loaded")
                if st.button("🔄 Reload Models"):
                    load_available_models()

        with col2:
            st.subheader("🔧 API Configuration")
            st.write(f"**🌐 API Base URL:** {API_BASE_URL}")
            st.write(f"**📡 Environment:** {'Production' if 'prod' in API_BASE_URL else 'Development'}")

            # Test API connection
            if st.button("🔌 Test API Connection"):
                try:
                    response = requests.get(f"{API_BASE_URL}/health", timeout=5)
                    if response.status_code == 200:
                        st.success("✅ API connection successful")
                    else:
                        st.error(f"❌ API connection failed: {response.status_code}")
                except Exception as e:
                    st.error(f"❌ API connection error: {str(e)}")


if __name__ == "__main__":
    main()
