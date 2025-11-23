"""
Streamlit-based Chatbot Frontend
Modern, interactive UI for the AI Chatbot with RAG capabilities
"""

import streamlit as st
import sys
import os
import io
import json
from inference import Chatbot
from rag_system import RAGSystem

# Page configuration
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(102, 126, 234, 0.3);
    }
    .rag-indicator {
        font-size: 0.8rem;
        color: #667eea;
        font-style: italic;
        margin-top: 0.5rem;
    }
    .message-user {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: right;
    }
    .message-assistant {
        background: #f0f0f0;
        color: #333;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #667eea;
    }
    /* Sidebar improvements */
    .sidebar-section {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 3px solid #667eea;
    }
    .info-box {
        background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%);
        padding: 0.75rem;
        border-radius: 6px;
        margin: 0.5rem 0;
        border: 1px solid #e0e0e0;
    }
    .stat-badge {
        display: inline-block;
        background: #667eea;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.25rem 0;
    }
    h3 {
        color: #667eea;
        font-size: 1.1rem;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    .stFileUploader > div > div {
        border: 2px dashed #667eea;
        border-radius: 8px;
        padding: 1rem;
        background: #f8f9fa;
    }
    .stFileUploader > div > div:hover {
        border-color: #764ba2;
        background: #f0f0f0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chatbot' not in st.session_state:
    with st.spinner("Initializing chatbot..."):
        st.session_state.chatbot = Chatbot(model_name="llama3.2", use_ollama=True, use_rag=True)
        st.session_state.chatbot_ready = True

if 'messages' not in st.session_state:
    st.session_state.messages = []

# Header
st.markdown("""
<div class="main-header">
    <h1>🤖 AI Chatbot with RAG</h1>
    <p>Intelligent Conversations with Retrieval-Augmented Generation</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    # Model Information Section
    st.markdown("### 🤖 Model Information")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("**Model:**")
    with col2:
        st.markdown('<span class="stat-badge">llama3.2</span>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("**RAG:**")
    with col2:
        rag_status = "✅ Enabled" if st.session_state.chatbot.use_rag else "❌ Disabled"
        st.markdown(f'<span class="stat-badge" style="background: {"#4caf50" if st.session_state.chatbot.use_rag else "#f44336"}">{rag_status}</span>', unsafe_allow_html=True)
    
    if st.session_state.chatbot.rag_system:
        if hasattr(st.session_state.chatbot.rag_system, 'get_collection_info'):
            rag_info = st.session_state.chatbot.rag_system.get_collection_info()
            doc_count = rag_info['total_documents']
            vector_store = rag_info['vector_store']
        else:
            # Fallback for older versions
            if hasattr(st.session_state.chatbot.rag_system, 'documents'):
                doc_count = len(st.session_state.chatbot.rag_system.documents)
            elif hasattr(st.session_state.chatbot.rag_system, 'collection'):
                doc_count = len(st.session_state.chatbot.rag_system.collection.get()['ids'])
            else:
                doc_count = 0
            vector_store = "Unknown"
        
        st.markdown(f"""
        <div class="info-box">
            <strong>📚 Knowledge Base</strong><br>
            <span style="font-size: 1.1rem; color: #667eea; font-weight: bold;">{doc_count}</span> documents<br>
            <small style="color: #666;">Storage: {vector_store}</small>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Conversation Controls Section
    st.markdown("### 💬 Conversation")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Reset", use_container_width=True, help="Clear conversation history"):
            st.session_state.chatbot.reset_conversation()
            st.session_state.messages = []
            st.success("Conversation reset!")
            st.rerun()
    
    with col2:
        if st.button("📋 History", use_container_width=True, help="View conversation history"):
            history = st.session_state.chatbot.get_conversation_history()
            if history:
                with st.expander("Conversation History", expanded=True):
                    st.json(history)
            else:
                st.info("No conversation history")
    
    st.markdown("---")
    
    # RAG Knowledge Base Management
    st.markdown("### 📚 Knowledge Base")
    
    if st.session_state.chatbot.rag_system:
        # File upload section
        st.markdown("#### 📤 Upload Documents")
        st.caption("Add documents to enhance chatbot knowledge")
        
        uploaded_files = st.file_uploader(
            "Choose files",
            type=['txt', 'json', 'md', 'pdf', 'csv'],
            accept_multiple_files=True,
            help="Supported: .txt, .json, .md, .pdf, .csv",
            label_visibility="collapsed"
        )
        
        if uploaded_files:
            st.success(f"📎 {len(uploaded_files)} file(s) selected")
            for file in uploaded_files:
                st.caption(f"• {file.name}")
        
        st.markdown("**Metadata (Optional):**")
        doc_source = st.text_input(
            "Source", 
            key="doc_source", 
            help="e.g., 'Finance Guide', 'Technical Docs'",
            placeholder="Document source..."
        )
        doc_category = st.text_input(
            "Category", 
            key="doc_category", 
            help="e.g., 'Finance', 'Technology'",
            placeholder="Document category..."
        )
        
        if uploaded_files and st.button("➕ Add Files to Knowledge Base", use_container_width=True, type="primary"):
            added_count = 0
            error_count = 0
            
            with st.spinner("Processing files..."):
                for uploaded_file in uploaded_files:
                    try:
                        # Read file content based on type
                        file_extension = uploaded_file.name.split('.')[-1].lower()
                        file_content = uploaded_file.read()
                        
                        # Process different file types
                        if file_extension == 'txt' or file_extension == 'md':
                            text = file_content.decode('utf-8')
                            # Split into chunks if too long (max 1000 chars per chunk)
                            chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
                            
                        elif file_extension == 'json':
                            data = json.loads(file_content.decode('utf-8'))
                            chunks = []
                            if isinstance(data, list):
                                for item in data:
                                    if isinstance(item, dict):
                                        text = item.get('text', item.get('content', item.get('output', str(item))))
                                        chunks.append(str(text))
                                    else:
                                        chunks.append(str(item))
                            elif isinstance(data, dict):
                                for key, value in data.items():
                                    chunks.append(f"{key}: {value}")
                            else:
                                chunks = [str(data)]
                                
                        elif file_extension == 'csv':
                            import pandas as pd
                            import io
                            df = pd.read_csv(io.StringIO(file_content.decode('utf-8')))
                            chunks = []
                            for _, row in df.iterrows():
                                chunk = " | ".join([f"{col}: {row[col]}" for col in df.columns])
                                chunks.append(chunk)
                                
                        elif file_extension == 'pdf':
                            try:
                                import PyPDF2
                                pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
                                chunks = []
                                for page in pdf_reader.pages:
                                    text = page.extract_text()
                                    if text:
                                        # Split long pages into chunks
                                        page_chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
                                        chunks.extend(page_chunks)
                            except ImportError:
                                st.warning(f"PDF support requires PyPDF2. Install with: pip install PyPDF2")
                                chunks = [f"[PDF file: {uploaded_file.name}]"]
                        else:
                            # Try to decode as text
                            try:
                                text = file_content.decode('utf-8')
                                chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
                            except:
                                chunks = [f"[Binary file: {uploaded_file.name}]"]
                        
                        # Add chunks to knowledge base
                        metadata_base = {}
                        if doc_source:
                            metadata_base["source"] = doc_source
                        if doc_category:
                            metadata_base["category"] = doc_category
                        metadata_base["filename"] = uploaded_file.name
                        metadata_base["file_type"] = file_extension
                        
                        for i, chunk in enumerate(chunks):
                            if chunk.strip():  # Only add non-empty chunks
                                metadata = metadata_base.copy()
                                if len(chunks) > 1:
                                    metadata["chunk"] = i + 1
                                    metadata["total_chunks"] = len(chunks)
                                
                                st.session_state.chatbot.rag_system.add_document(chunk, metadata)
                                added_count += 1
                                
                    except Exception as e:
                        error_count += 1
                        st.error(f"Error processing {uploaded_file.name}: {str(e)}")
            
            if added_count > 0:
                # Get updated count
                if hasattr(st.session_state.chatbot.rag_system, 'get_collection_info'):
                    rag_info = st.session_state.chatbot.rag_system.get_collection_info()
                    total_docs = rag_info['total_documents']
                else:
                    total_docs = len(st.session_state.chatbot.rag_system.documents) if hasattr(st.session_state.chatbot.rag_system, 'documents') else 0
                
                st.success(f"✅ Added {added_count} document(s) from {len(uploaded_files)} file(s)! Total documents: {total_docs}")
                if error_count > 0:
                    st.warning(f"⚠️ {error_count} file(s) had errors")
                st.rerun()
            else:
                st.warning("No documents were added. Please check file format.")
        
        st.markdown("---")
        
        # View documents
        st.markdown("#### 📖 View Documents")
        if st.button("View Knowledge Base", use_container_width=True, help="Browse uploaded documents"):
            # Check vector store type
            use_chroma = False
            if hasattr(st.session_state.chatbot.rag_system, 'get_collection_info'):
                rag_info = st.session_state.chatbot.rag_system.get_collection_info()
                use_chroma = rag_info.get('vector_store') == 'ChromaDB'
            elif hasattr(st.session_state.chatbot.rag_system, 'use_chroma'):
                use_chroma = st.session_state.chatbot.rag_system.use_chroma
            
            if use_chroma:
                # Get documents from ChromaDB
                collection_data = st.session_state.chatbot.rag_system.collection.get(limit=10)
                if collection_data['ids']:
                    for i, doc_id in enumerate(collection_data['ids'][:10], 1):
                        with st.expander(f"Document {i} (ID: {doc_id})"):
                            st.write(collection_data['documents'][i-1])
                            if collection_data.get('metadatas'):
                                st.caption(f"Source: {collection_data['metadatas'][i-1].get('source', 'Unknown')}")
                else:
                    st.info("No documents in knowledge base")
            else:
                # Fallback for file-based storage
                docs = st.session_state.chatbot.rag_system.documents
                for i, doc in enumerate(docs[:10], 1):
                    with st.expander(f"Document {i}"):
                        st.write(doc)
                        if st.session_state.chatbot.rag_system.metadata:
                            st.caption(f"Source: {st.session_state.chatbot.rag_system.metadata[i-1].get('source', 'Unknown')}")
    
    st.markdown("---")
    
    # About Section
    with st.expander("ℹ️ About", expanded=False):
        st.markdown("""
        **Powered by:**
        - 🤖 **Ollama** - LLM inference
        - 🧠 **RAG** - Retrieval-Augmented Generation
        - 🗄️ **ChromaDB** - Vector database
        - ⚡ **Streamlit** - Web interface
        
        **Model:** llama3.2
        """)
    
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0; color: #999; font-size: 0.85rem;">
        AI Chatbot with RAG<br>
        <small>Built with ❤️</small>
    </div>
    """, unsafe_allow_html=True)

# Main chat interface
st.header("💬 Chat")

# Display chat messages
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(f"""
        <div class="message-user">
            <strong>You:</strong><br>
            {message["content"]}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="message-assistant">
            <strong>Assistant:</strong><br>
            {message["content"]}
        </div>
        """, unsafe_allow_html=True)

# Chat input
user_input = st.chat_input("Type your message here...")

if user_input:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Generate response
    with st.spinner("Thinking..."):
        response = st.session_state.chatbot.chat(user_input)
        
        # Add RAG indicator if enabled
        rag_info = ""
        if st.session_state.chatbot.use_rag and st.session_state.chatbot.rag_system:
            rag_info = "\n\n✨ *Enhanced with RAG*"
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": response + rag_info
        })
    
    st.rerun()

# Footer
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("🤖 Powered by Ollama & llama3.2")
with col2:
    st.caption("🧠 Enhanced with RAG")
with col3:
    st.caption("⚡ Built with Streamlit")

