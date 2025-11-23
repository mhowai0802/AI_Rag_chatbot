"""Streamlit frontend application for Finance Chatbot."""
import streamlit as st
import requests
import json
import io
from typing import List, Dict

# Page configuration
st.set_page_config(
    page_title="Finance Knowledge Chatbot",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = st.sidebar.text_input(
    "API Base URL",
    value="http://localhost:8000",
    help="Base URL for the FastAPI backend"
)

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "generation_history" not in st.session_state:
    st.session_state.generation_history = []


def check_api_health() -> bool:
    """Check if API is available."""
    try:
        response = requests.get(f"{API_BASE_URL}/api/health", timeout=5)
        return response.status_code == 200
    except:
        return False


def send_chat_message(message: str, context: str = None) -> str:
    """Send chat message to API."""
    try:
        payload = {"message": message}
        if context:
            payload["context"] = context
        
        response = requests.post(
            f"{API_BASE_URL}/api/chat",
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        return response.json()["response"]
    except requests.exceptions.RequestException as e:
        return f"Error: {str(e)}"


def generate_content(prompt: str, max_length: int = 512, temperature: float = 0.7,
                    top_p: float = 0.9, top_k: int = 50) -> str:
    """Generate content using API."""
    try:
        payload = {
            "prompt": prompt,
            "max_length": max_length,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k
        }
        
        response = requests.post(
            f"{API_BASE_URL}/api/generate",
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        return response.json()["generated_text"]
    except requests.exceptions.RequestException as e:
        return f"Error: {str(e)}"


def add_document_to_rag(text: str, metadata: Dict = None) -> Dict:
    """Add document to RAG knowledge base via API."""
    try:
        payload = {
            "text": text,
            "metadata": metadata or {}
        }
        
        response = requests.post(
            f"{API_BASE_URL}/api/rag/add-document",
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}


def clear_rag_system() -> Dict:
    """Clear all documents from RAG knowledge base via API."""
    try:
        response = requests.delete(
            f"{API_BASE_URL}/api/rag/clear",
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}


def get_rag_status() -> Dict:
    """Get RAG system status."""
    try:
        response = requests.get(f"{API_BASE_URL}/api/rag/status", timeout=5)
        response.raise_for_status()
        return response.json()
    except:
        return {"rag_enabled": False, "total_documents": 0}


# Main UI
st.title("💰 Finance Knowledge Chatbot")
st.markdown("Ask me about finance, stocks, markets, economics, and more!")

# Sidebar
st.sidebar.header("⚙️ Settings")

# Check API health
api_status = check_api_health()
if api_status:
    st.sidebar.success("✅ API Connected")
else:
    st.sidebar.error("❌ API Not Available")
    st.sidebar.info("Make sure the FastAPI backend is running on the specified URL")

# Finance topics suggestions
st.sidebar.header("💡 Try Asking About:")
finance_topics = [
    "Stock market trends",
    "Earnings reports",
    "Interest rates",
    "Inflation",
    "Cryptocurrency",
    "IPO news",
    "Federal Reserve decisions",
    "Economic indicators",
    "Dividend announcements",
    "Market volatility"
]

for topic in finance_topics:
    st.sidebar.markdown(f"- {topic}")

# Main tabs
tab1, tab2, tab3 = st.tabs(["💬 Finance Chatbot", "📚 Finance Knowledge", "🔧 Tech Flow"])

# Chatbot Tab
with tab1:
    st.header("Finance Chatbot")
    st.markdown("Ask me questions about finance, markets, economics, and financial news")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for i, chat in enumerate(st.session_state.chat_history):
            with st.chat_message("user"):
                st.write(chat["user"])
            with st.chat_message("assistant"):
                st.write(chat["assistant"])
    
    # Chat input
    user_input = st.chat_input("Ask about finance, stocks, markets...")
    
    if user_input:
        # Add user message to history
        st.session_state.chat_history.append({"user": user_input, "assistant": ""})
        
        # Build context from recent history
        context = None
        if len(st.session_state.chat_history) > 1:
            recent_chats = st.session_state.chat_history[-5:-1]  # Last 4 exchanges
            context = "\n".join([
                f"User: {c['user']}\nBot: {c['assistant']}"
                for c in recent_chats if c['assistant']
            ])
        
        # Get response
        with st.spinner("Analyzing financial data..."):
            response = send_chat_message(user_input, context)
            st.session_state.chat_history[-1]["assistant"] = response
        
        # Rerun to update display
        st.rerun()
    
    # Clear chat button
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    with col2:
        if st.button("💡 Example Questions"):
            examples = [
                "What is the current state of the stock market?",
                "Explain what inflation means",
                "Tell me about recent earnings reports",
                "What are interest rates?",
                "How does cryptocurrency work?"
            ]
            st.session_state.example_questions = examples
            st.rerun()

# Finance Knowledge Tab
with tab2:
    st.header("Finance Knowledge Base")
    
    # RAG Status
    rag_status_info = get_rag_status()
    if rag_status_info.get("rag_enabled"):
        col1, col2 = st.columns([3, 1])
        with col1:
            st.success(f"✅ RAG System Active - {rag_status_info.get('total_documents', 0)} documents in knowledge base")
        with col2:
            if st.button("🗑️ Clear RAG System", type="secondary", use_container_width=True, 
                        help="Delete all documents from the knowledge base"):
                with st.spinner("Clearing RAG system..."):
                    result = clear_rag_system()
                    if "error" in result:
                        st.error(f"Error clearing RAG system: {result['error']}")
                    else:
                        st.success(f"✅ {result.get('message', 'RAG system cleared successfully')}")
                        st.info(f"Deleted {result.get('documents_deleted', 0)} documents")
                        st.rerun()
    else:
        st.warning("⚠️ RAG System not available")
    
    st.markdown("---")
    
    # PDF Upload Section
    st.subheader("📤 Upload PDF Documents")
    st.markdown("Upload PDF files to add them to the chatbot's knowledge base. The chatbot will be able to answer questions based on the content of uploaded documents.")
    
    uploaded_files = st.file_uploader(
        "Choose PDF files to upload",
        type=['pdf'],
        accept_multiple_files=True,
        help="Select one or more PDF files to add to the knowledge base"
    )
    
    if uploaded_files:
        st.info(f"📎 {len(uploaded_files)} PDF file(s) selected")
        for file in uploaded_files:
            st.caption(f"• {file.name} ({file.size:,} bytes)")
    
    # Metadata inputs
    col1, col2 = st.columns(2)
    with col1:
        doc_source = st.text_input(
            "Document Source (Optional)",
            help="e.g., 'Finance Guide', 'Annual Report', 'Research Paper'",
            placeholder="Enter source name..."
        )
    with col2:
        doc_category = st.text_input(
            "Category (Optional)",
            help="e.g., 'Finance', 'Economics', 'Market Analysis'",
            placeholder="Enter category..."
        )
    
    # Process files button
    if uploaded_files and st.button("📥 Upload & Process PDFs", type="primary", use_container_width=True):
        added_count = 0
        error_count = 0
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, uploaded_file in enumerate(uploaded_files):
            try:
                status_text.text(f"Processing {uploaded_file.name}... ({idx + 1}/{len(uploaded_files)})")
                
                # Read PDF file
                file_content = uploaded_file.read()
                
                # Process PDF
                try:
                    import PyPDF2
                    pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
                    chunks = []
                    
                    for page_num, page in enumerate(pdf_reader.pages):
                        text = page.extract_text()
                        if text.strip():
                            # Split long pages into chunks (max 1000 chars per chunk)
                            page_chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
                            chunks.extend(page_chunks)
                    
                    if not chunks:
                        st.warning(f"No text extracted from {uploaded_file.name}")
                        error_count += 1
                        continue
                    
                except ImportError:
                    st.error("PyPDF2 is not installed. Please install it: pip install PyPDF2")
                    error_count += 1
                    continue
                except Exception as e:
                    st.error(f"Error reading PDF {uploaded_file.name}: {str(e)}")
                    error_count += 1
                    continue
                
                # Add chunks to RAG system
                metadata_base = {
                    "filename": uploaded_file.name,
                    "file_type": "pdf"
                }
                if doc_source:
                    metadata_base["source"] = doc_source
                if doc_category:
                    metadata_base["category"] = doc_category
                
                for chunk_idx, chunk in enumerate(chunks):
                    if chunk.strip():
                        metadata = metadata_base.copy()
                        if len(chunks) > 1:
                            metadata["chunk"] = chunk_idx + 1
                            metadata["total_chunks"] = len(chunks)
                        
                        result = add_document_to_rag(chunk, metadata)
                        if "error" not in result:
                            added_count += 1
                        else:
                            st.warning(f"Error adding chunk {chunk_idx + 1} from {uploaded_file.name}: {result.get('error')}")
                
                progress_bar.progress((idx + 1) / len(uploaded_files))
                
            except Exception as e:
                error_count += 1
                st.error(f"Error processing {uploaded_file.name}: {str(e)}")
        
        status_text.empty()
        progress_bar.empty()
        
        if added_count > 0:
            # Refresh RAG status
            rag_status_info = get_rag_status()
            st.success(f"✅ Successfully added {added_count} document chunk(s) from {len(uploaded_files)} file(s)!")
            st.info(f"📊 Total documents in knowledge base: {rag_status_info.get('total_documents', 0)}")
            if error_count > 0:
                st.warning(f"⚠️ {error_count} file(s) had errors")
            st.rerun()
        else:
            st.error("❌ No documents were added. Please check the errors above.")
    
    st.markdown("---")
    
    # Common Finance Topics
    st.subheader("📚 Common Finance Topics")
    st.markdown("""
    **Stock Market:**
    - Stock prices, indices (S&P 500, Dow Jones, NASDAQ)
    - Market trends and analysis
    - Trading strategies
    
    **Economics:**
    - GDP (Gross Domestic Product)
    - Inflation and deflation
    - Interest rates
    - Unemployment rates
    
    **Investments:**
    - Stocks, bonds, ETFs
    - Mutual funds
    - Cryptocurrency
    - Real estate investment
    
    **Corporate Finance:**
    - Earnings reports
    - Dividends
    - Mergers and acquisitions
    - IPOs (Initial Public Offerings)
    
    **Banking:**
    - Federal Reserve decisions
    - Banking regulations
    - Credit and loans
    """)
    
    # History
    if st.session_state.generation_history:
        st.markdown("---")
        st.subheader("Recent Generations")
        for i, item in enumerate(reversed(st.session_state.generation_history[-5:])):
            with st.expander(f"Generation #{len(st.session_state.generation_history) - i}"):
                st.write("**Prompt:**")
                st.write(item["prompt"])
                st.write("**Generated:**")
                st.write(item["generated"])

# Tech Flow Tab
with tab3:
    st.header("🔧 Technical Details")
    
    # Model Information
    st.subheader("🤖 Model")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Primary Model:**
        - **Ollama** (llama3.2)
        - Local inference engine
        - Handles KV cache internally
        
        **Fallback Model:**
        - **GPT-2** (HuggingFace)
        - Base: 124M parameters
        - Fine-tuned on finance data
        """)
    with col2:
        st.markdown("""
        **Inference Parameters:**
        - Max Length: 512 tokens
        - Temperature: 0.7
        - Top-p: 0.9 (nucleus sampling)
        - Top-k: 50
        - Device: CPU (CUDA if available)
        """)
    
    st.markdown("---")
    
    # Fine-tuning Details
    st.subheader("📚 Fine-tuning")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Method:**
        - **LoRA** (Low-Rank Adaptation)
        - Library: **PEFT** (Parameter-Efficient Fine-Tuning)
        - Efficient training with minimal parameters
        
        **LoRA Configuration:**
        - Rank (r): 16
        - Alpha: 32
        - Target: Attention layers
        """)
    with col2:
        st.markdown("""
        **Training Parameters:**
        - Epochs: 3-5
        - Batch Size: 4
        - Learning Rate: 2e-4 to 5e-5
        - Gradient Accumulation: 4 steps
        - Warmup Steps: 100
        - Max Sequence Length: 512
        
        **Optimization:**
        - FP16 mixed precision
        - Quantization: 4-bit/8-bit (optional)
        """)
    
    st.markdown("---")
    
    # Training Data Examples
    st.subheader("📊 Training Data Examples")
    st.markdown("""
    **Data Source:** `data/finance/finance_training_data.json`
    
    **Format:** JSON array with `input` and `output` fields
    """)
    
    # Example data samples
    example_data = [
        {
            "input": "What is the stock market?",
            "output": "The stock market is a marketplace where shares of publicly traded companies are bought and sold. It provides a platform for companies to raise capital by selling ownership stakes (stocks) to investors, and for investors to buy and sell these stocks. Major stock exchanges include the NYSE (New York Stock Exchange) and NASDAQ."
        },
        {
            "input": "What is a bull market?",
            "output": "A bull market is a financial market condition characterized by rising prices and optimistic investor sentiment. During a bull market, stock prices generally trend upward over an extended period, typically 20% or more from recent lows. Investors are confident, economic indicators are positive, and there's widespread buying activity."
        },
        {
            "input": "What is an ETF?",
            "output": "An ETF (Exchange-Traded Fund) is a type of investment fund that holds a collection of stocks, bonds, or other assets and trades on stock exchanges like individual stocks. ETFs offer diversification, lower costs than mutual funds, and the flexibility of trading throughout the day. Popular ETFs track market indices like the S&P 500."
        },
        {
            "input": "What is inflation?",
            "output": "Inflation is the rate at which the general level of prices for goods and services rises over time, eroding purchasing power. It's typically measured by the Consumer Price Index (CPI). Moderate inflation (around 2%) is considered healthy for economic growth, but high inflation can reduce purchasing power and economic stability. Central banks use monetary policy to control inflation."
        },
        {
            "input": "What is diversification?",
            "output": "Diversification is an investment strategy that spreads investments across different assets, sectors, industries, or geographic regions to reduce risk. The principle is that different investments will perform differently under various conditions, so losses in one area may be offset by gains in another. Diversification helps protect portfolios from significant losses."
        }
    ]
    
    # Show examples in expandable sections
    for i, example in enumerate(example_data, 1):
        with st.expander(f"Example {i}: {example['input']}", expanded=(i == 1)):
            st.markdown(f"**Input:** {example['input']}")
            st.markdown(f"**Output:** {example['output']}")
            json_example = json.dumps(example, indent=2)
            st.code(json_example, language='json')
    
    st.info(f"📚 **Total Training Examples:** 50 finance Q&A pairs covering topics like stocks, bonds, ETFs, market analysis, economic concepts, investment strategies, and more.")
    
    st.markdown("---")
    
    # KV Cache
    st.subheader("⚡ KV Cache")
    st.markdown("""
    **Status:** ✅ Enabled
    
    **Current Implementation:**
    - KV cache enabled (`use_kv_cache=True`)
    - **Ollama**: KV cache handled internally by Ollama service (automatic)
    - **HuggingFace**: Proper KV cache implementation using incremental forward passes
    
    **How it works:**
    - Stores computed key-value pairs from previous tokens
    - Avoids recomputation in multi-turn conversations
    - Speeds up generation significantly (especially for multi-turn conversations)
    - Only processes new tokens, reusing cached key-value pairs
    
    **Implementation Details:**
    - **Ollama**: KV cache is handled automatically by the Ollama service
    - **HuggingFace**: Uses `model.forward()` with incremental generation
    - KV cache persists across conversation turns until conversation is reset
    - Automatically resets when conversation history is truncated
    """)
    
    st.markdown("---")
    
    # RAG System
    st.subheader("🔍 RAG (Retrieval-Augmented Generation)")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **RAG System:**
        - Custom RAGSystem class
        - Document retrieval and context augmentation
        - Integrated with chatbot responses
        
        **Embedding Model:**
        - **text2vec3-small** (via Ollama)
        - 384-dimensional embeddings
        - Fast and efficient for retrieval
        - Fallback: bge-small, nomic-embed-text, or simple embedding
        
        **HyDE (Hypothetical Document Embeddings):**
        - ❌ Disabled by default
        - Can be enabled for improved retrieval relevance
        - Generates hypothetical answer first
        - Embeds hypothetical doc instead of query
        """)
    with col2:
        st.markdown("""
        **Retrieval:**
        - Top-k: 3 documents (default)
        - Cosine similarity search
        - Context injected into prompts
        
        **Document Processing:**
        - Chunking: 1000 characters per chunk
        - Metadata support (source, category, filename)
        - PDF extraction via PyPDF2
        
        **Standard Retrieval Process:**
        1. User query → Embed query directly
        2. Retrieve documents using query embedding
        3. Use retrieved docs + original query for final answer
        
        **HyDE Process (if enabled):**
        1. User query → Generate hypothetical answer
        2. Embed hypothetical answer
        3. Retrieve documents using HyDE embedding
        4. Use retrieved docs + original query for final answer
        """)
    
    st.markdown("---")
    
    # Detailed RAG Flow
    st.subheader("🔄 RAG Process Flow")
    
    st.markdown("""
    **Complete RAG Pipeline:**
    """)
    
    # RAG Flow Steps
    st.markdown("""
    #### 📥 1. Document Ingestion & Chunking
    
    **Document Processing:**
    - Documents are received via API (`/api/rag/add-document`) or file upload
    - Text extraction: Supports plain text, PDF (via PyPDF2), JSON files
    - **Chunking Strategy**: Fixed-size chunks of **1000 characters** per chunk
    - Chunking method: `text[i:i+1000]` - simple character-based splitting
    - Each chunk maintains metadata: `source`, `category`, `filename`, `chunk_index`
    
    **Example Chunking:**
    ```python
    # Long document split into chunks
    chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
    # Result: Multiple chunks, each max 1000 characters
    ```
    
    **Metadata Structure:**
    ```json
    {
      "source": "finance_knowledge",
      "category": "investment",
      "filename": "finance_guide.pdf",
      "chunk": 1,
      "total_chunks": 5
    }
    ```
    """)
    
    st.markdown("""
    #### 🔢 2. Embedding Generation
    
    **Embedding Process:**
    - Each chunk is converted to a dense vector representation
    - **Model**: `text2vec3-small` (via Ollama) - 384-dimensional embeddings
    - Embedding API: `ollama.embeddings(model="text2vec3-small", prompt=chunk_text)`
    - Fallback models: `bge-small`, `nomic-embed-text`, or simple TF-IDF
    
    **Embedding Characteristics:**
    - Dimension: 384 (text2vec3-small)
    - Type: Dense vector (floating point)
    - Normalization: L2 normalized for cosine similarity
    - Storage: Stored with document text and metadata in vector database
    
    **Example:**
    ```python
    embedding = ollama.embeddings(
        model="text2vec3-small",
        prompt=chunk_text
    )
    # Returns: [0.123, -0.456, 0.789, ...] (384 dimensions)
    ```
    """)
    
    st.markdown("""
    #### 💾 3. Vector Storage
    
    **Storage Options (Priority Order):**
    
    1. **ChromaDB** (Primary)
       - Location: `knowledge_base/chroma_db/`
       - Collection: `rag_knowledge`
       - Persistent storage with metadata filtering
       - Vector dimension: 384
       - Efficient similarity search
    
    2. **File-based** (Fallback)
       - Files: `documents.json`, `vector_store.pkl`
       - Format: JSON for documents, Pickle for embeddings
       - Used when ChromaDB unavailable
    
    **Storage Structure:**
    ```
    knowledge_base/
    ├── chroma_db/          # ChromaDB database files
    │   └── rag_knowledge/
    ├── documents.json      # File-based: document texts
    └── vector_store.pkl    # File-based: embeddings
    ```
    """)
    
    st.markdown("""
    #### 🔍 4. Query Processing & Retrieval
    
    **Query Flow:**
    
    1. **User Query Received**
       - Example: "What is the stock market?"
    
    2. **Query Embedding**
       - Same embedding model (`text2vec3-small`) used for query
       - Query converted to 384-dimensional vector
       ```python
       query_embedding = ollama.embeddings(
           model="text2vec3-small",
           prompt="What is the stock market?"
       )
       ```
    
    3. **Similarity Search**
       - **Method**: Cosine similarity (dot product of normalized vectors)
       - **Top-k**: Retrieve top 3 most similar chunks (default)
       - **Algorithm**: Vector database performs efficient nearest neighbor search
       - **Scoring**: Similarity scores range from 0.0 to 1.0
    
    4. **Result Filtering**
       - Minimum similarity threshold: 0.1 (10%)
       - Returns: `[(chunk_text, similarity_score, metadata), ...]`
       - Sorted by similarity (highest first)
    
    **Retrieval Code Flow:**
    ```python
    # 1. Embed query
    query_embedding = get_embedding(query)
    
    # 2. Search vector database
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k  # default: 3
    )
    
    # 3. Extract top-k chunks
    retrieved_chunks = [
        (doc, score, metadata) 
        for doc, score, metadata in results
        if score > 0.1  # relevance threshold
    ]
    ```
    """)
    
    st.markdown("""
    #### 📝 5. Context Augmentation
    
    **Prompt Construction:**
    
    Retrieved chunks are combined with the user query to create an enhanced prompt:
    
    ```
    Context from knowledge base:
    [Chunk 1: "The stock market is a marketplace..."]
    [Chunk 2: "Stocks represent ownership..."]
    [Chunk 3: "Major exchanges include NYSE..."]
    
    Based on the above context, answer the following question:
    User: What is the stock market?
    
    Assistant:
    ```
    
    **Context Formatting:**
    - Each retrieved chunk is prefixed with `[Chunk N: "..."]`
    - Chunks are ordered by relevance (highest similarity first)
    - Context is prepended to the user query
    - Total context length: ~3000 characters (3 chunks × 1000 chars)
    """)
    
    st.markdown("""
    #### 🤖 6. LLM Generation
    
    **Final Answer Generation:**
    - Enhanced prompt sent to LLM (Ollama llama3.2)
    - LLM generates response using retrieved context
    - Response is contextualized and factually grounded
    - Falls back to general knowledge if no relevant chunks found
    
    **Complete Flow Diagram:**
    ```
    User Query
        ↓
    Query Embedding (text2vec3-small)
        ↓
    Vector Search (ChromaDB)
        ↓
    Top-3 Chunks Retrieved
        ↓
    Context + Query → LLM Prompt
        ↓
    Contextualized Response
    ```
    """)
    
    st.markdown("---")
    
    # Vector Store
    st.subheader("💾 Vector Store")
    st.markdown("""
    **Primary: ChromaDB**
    - Vector database with persistent storage
    - Location: `knowledge_base/chroma_db/`
    - Collection: `rag_knowledge`
    - Efficient similarity search with metadata filtering
    - Vector dimension: 384
    
    **Fallback: File-based Storage**
    - JSON + Pickle format
    - Used if ChromaDB unavailable
    - Files: `documents.json`, `vector_store.pkl`
    """)
    
    # Current RAG Status
    st.markdown("---")
    st.subheader("📊 Current Status")
    rag_status_info = get_rag_status()
    if rag_status_info.get("rag_enabled"):
        st.success(f"✅ RAG System: Active")
        st.info(f"📚 Total Documents: {rag_status_info.get('total_documents', 0)}")
        
        # Determine vector store
        vector_store = rag_status_info.get('vector_store', 'Unknown')
        quantization = rag_status_info.get('quantization', 'none')
        
        if vector_store == "ChromaDB":
            st.info(f"💾 Vector Store: **ChromaDB**")
            st.success(f"🔢 Embedding Model: **text2vec3-small** (384-dim)")
            hyde_enabled = rag_status_info.get('hyde_enabled', False)
            if hyde_enabled:
                hyde_model = rag_status_info.get('hyde_model', 'llama3.2')
                st.success(f"✨ HyDE: **Enabled** (model: {hyde_model})")
            else:
                st.info(f"✨ HyDE: Disabled")
        else:
            st.info(f"💾 Vector Store: {vector_store}")
    else:
        st.warning("⚠️ RAG System: Not available")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        Finance Knowledge Chatbot - Powered by Fine-tuned Language Models
    </div>
    """,
    unsafe_allow_html=True
)

