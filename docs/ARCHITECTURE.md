# System Architecture

Complete architecture documentation for the AI Chatbot system.

## Table of Contents

1. [System Overview](#system-overview)
2. [Component Architecture](#component-architecture)
3. [Data Flow](#data-flow)
4. [Technology Stack](#technology-stack)
5. [Deployment Architecture](#deployment-architecture)

---

## System Overview

The AI Chatbot system is a comprehensive platform for building intelligent conversational agents with:

- **Fine-tuning capabilities** for domain-specific models
- **RAG (Retrieval-Augmented Generation)** for context-aware responses
- **Content generation** for creative tasks
- **Multiple interfaces** (CLI, Web, API)

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    USER INTERFACES                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │ Streamlit│  │  Flask   │  │  FastAPI  │  │   CLI    │ │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘ │
└───────┼──────────────┼──────────────┼──────────────┼────────┘
        │              │              │              │
        └──────────────┼──────────────┼──────────────┘
                       │              │
        ┌──────────────▼──────────────▼──────────────┐
        │         CORE CHATBOT ENGINE                 │
        │  ┌──────────────────────────────────────┐   │
        │  │  Chatbot Class                      │   │
        │  │  - Conversation Management          │   │
        │  │  - Intent Detection                 │   │
        │  │  - Response Generation              │   │
        │  └──────────────┬─────────────────────┘   │
        └─────────────────┼──────────────────────────┘
                          │
        ┌─────────────────┼──────────────────────────┐
        │                 │                           │
        │  ┌─────────────▼─────────────┐            │
        │  │   RAG SYSTEM               │            │
        │  │  - Document Storage       │            │
        │  │  - Vector Search          │            │
        │  │  - Context Retrieval      │            │
        │  └─────────────┬─────────────┘            │
        │                 │                           │
        │  ┌─────────────▼─────────────┐            │
        │  │  CONTENT GENERATOR         │            │
        │  │  - Story Generation        │            │
        │  │  - Article Generation      │            │
        │  │  - Creative Content       │            │
        │  └─────────────┬─────────────┘            │
        └─────────────────┼──────────────────────────┘
                          │
        ┌─────────────────┼──────────────────────────┐
        │                 │                           │
        │  ┌─────────────▼─────────────┐            │
        │  │   LANGUAGE MODELS          │            │
        │  │  - Ollama (default)        │            │
        │  │  - HuggingFace (fallback)  │            │
        │  │  - Fine-tuned Models       │            │
        │  └─────────────────────────────┘            │
        └─────────────────────────────────────────────┘
```

---

## Component Architecture

### 1. Core Chatbot Engine

**Location:** `src/core/chatbot.py`

**Responsibilities:**
- Model loading and management
- Conversation state management
- Intent detection
- Response generation
- Integration with RAG and content generation

**Key Classes:**
- `Chatbot`: Main chatbot class
- `OptimizedChatbot`: KV cache optimized version

**Dependencies:**
- RAG System (`src/rag/`)
- Content Generator (`src/content/`)
- Language Models (Ollama/HuggingFace)

### 2. RAG System

**Location:** `src/rag/rag_system.py`

**Responsibilities:**
- Document storage and indexing
- Vector embeddings generation
- Similarity search
- Context retrieval and formatting

**Key Classes:**
- `RAGSystem`: Main RAG implementation
- `RAGSystemChroma`: ChromaDB-specific implementation

**Storage:**
- ChromaDB (default) for vector storage
- File-based fallback (JSON + pickle)

**Dependencies:**
- Ollama (for embeddings)
- ChromaDB (for vector storage)
- scikit-learn (for similarity calculations)

### 3. Content Generator

**Location:** `src/content/content_generator.py`

**Responsibilities:**
- Story generation
- Article generation
- Poem generation
- Text enhancement

**Key Classes:**
- `ContentGenerator`: Main content generation class

**Dependencies:**
- Ollama (for LLM generation)
- NLTK (for NLP processing)
- Template-based fallback

### 4. Training System

**Location:** `src/training/`

**Responsibilities:**
- Data collection and preprocessing
- Model fine-tuning
- Training pipeline management

**Key Modules:**
- `fine_tune.py`: Fine-tuning functions
- `data_utils.py`: Data preprocessing
- `finance_data_collector.py`: Finance-specific data collection

**Dependencies:**
- PyTorch
- HuggingFace Transformers
- PEFT (for LoRA)
- BitsAndBytes (for quantization)

### 5. API Layer

**Location:** `api/main.py`

**Responsibilities:**
- REST API endpoints
- Request/response handling
- Model management
- Health checks

**Endpoints:**
- `POST /api/chat`: Chatbot interaction
- `POST /api/generate`: Content generation
- `GET /api/health`: Health check
- `POST /api/reload-model`: Model reloading

**Dependencies:**
- FastAPI
- Uvicorn
- Pydantic

### 6. Web Interfaces

**Location:** `web/`

**Responsibilities:**
- User interface rendering
- User interaction handling
- Real-time updates

**Applications:**
- Streamlit (`web/streamlit/app.py`)
- Flask (`web/flask/app.py`)

**Dependencies:**
- Streamlit
- Flask
- Requests (for API calls)

---

## Data Flow

### 1. Chat Flow

```
User Input
    ↓
Chatbot.chat()
    ↓
Intent Detection
    ↓
┌─────────────────┬─────────────────┐
│                 │                 │
Story Intent    Generate Intent   Question Intent
│                 │                 │
Content Gen.   Content Gen.      RAG Retrieval
│                 │                 │
└─────────────────┴─────────────────┘
    ↓
LLM Generation (Ollama/HuggingFace)
    ↓
Response Formatting
    ↓
Conversation History Update
    ↓
User Response
```

### 2. RAG Flow

```
User Query
    ↓
RAGSystem.retrieve()
    ↓
Query Embedding (Ollama)
    ↓
Vector Search (ChromaDB)
    ↓
Similarity Calculation
    ↓
Top-K Document Retrieval
    ↓
Context Formatting
    ↓
Context + Query → LLM
    ↓
Enhanced Response
```

### 3. Training Flow

```
Raw Data
    ↓
Data Collection
    ↓
Data Preprocessing
    ↓
Tokenization
    ↓
Dataset Creation
    ↓
Model Loading (Base Model)
    ↓
LoRA Configuration
    ↓
Fine-tuning Loop
    ↓
Model Saving
    ↓
Fine-tuned Model
```

---

## Technology Stack

### Core Technologies

- **Python 3.8+**: Main programming language
- **PyTorch**: Deep learning framework
- **Transformers**: HuggingFace transformers library
- **Ollama**: Local LLM inference engine

### NLP Libraries

- **NLTK**: Natural language processing
- **spaCy**: Advanced NLP
- **SentencePiece**: Tokenization

### Vector Storage

- **ChromaDB**: Vector database (default)
- **scikit-learn**: Similarity calculations (fallback)

### Web Frameworks

- **FastAPI**: Modern Python web framework
- **Streamlit**: Rapid web app development
- **Flask**: Traditional web framework

### Training

- **PEFT**: Parameter-Efficient Fine-Tuning (LoRA)
- **BitsAndBytes**: Quantization support
- **Accelerate**: Training acceleration

### Data Processing

- **Pandas**: Data manipulation
- **NumPy**: Numerical computing
- **Datasets**: Dataset management

---

## Deployment Architecture

### Development Environment

```
┌─────────────────────────────────────┐
│     Development Machine              │
│  ┌───────────────────────────────┐  │
│  │  Python Virtual Environment   │  │
│  │  - Core Modules               │  │
│  │  - Dependencies               │  │
│  └───────────────────────────────┘  │
│  ┌───────────────────────────────┐  │
│  │  Ollama Service               │  │
│  │  - Model Storage              │  │
│  │  - Inference Engine           │  │
│  └───────────────────────────────┘  │
│  ┌───────────────────────────────┐  │
│  │  ChromaDB                     │  │
│  │  - Vector Storage             │  │
│  └───────────────────────────────┘  │
└─────────────────────────────────────┘
```

### Production Deployment

```
┌─────────────────────────────────────────────┐
│           Load Balancer                     │
└──────────────┬─────────────────────────────┘
               │
    ┌──────────┼──────────┐
    │          │          │
┌───▼───┐  ┌──▼───┐  ┌───▼───┐
│ API 1 │  │ API 2│  │ API 3 │
└───┬───┘  └──┬───┘  └───┬───┘
    │         │          │
    └─────────┼──────────┘
              │
    ┌─────────▼─────────┐
    │  Chatbot Service   │
    │  - Model Loading   │
    │  - Inference       │
    └─────────┬─────────┘
              │
    ┌─────────┼─────────┐
    │         │         │
┌───▼───┐ ┌──▼───┐ ┌───▼───┐
│ Ollama│ │Chroma│ │Storage│
└───────┘ └──────┘ └───────┘
```

### Container Deployment (Docker)

```dockerfile
# Example Dockerfile structure
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY web/ ./web/

EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## Scalability Considerations

### Horizontal Scaling

- **Stateless API**: API endpoints are stateless, allowing horizontal scaling
- **Load Balancing**: Multiple API instances behind load balancer
- **Model Replication**: Multiple model instances for high availability

### Vertical Scaling

- **GPU Acceleration**: Use CUDA-capable GPUs for faster inference
- **Memory Optimization**: Use quantization and LoRA for memory efficiency
- **Caching**: Implement response caching for common queries

### Database Scaling

- **ChromaDB Clustering**: Scale ChromaDB across multiple nodes
- **Vector Index Optimization**: Use optimized vector indexes
- **Sharding**: Shard knowledge base by domain/topic

---

## Security Considerations

### Authentication

- API key authentication for API endpoints
- User session management for web interfaces

### Data Privacy

- Local model inference (no data sent to external services)
- Encrypted storage for sensitive data
- User data isolation

### Input Validation

- Input sanitization
- Rate limiting
- Request size limits

---

## Monitoring and Logging

### Metrics

- Request latency
- Model inference time
- Error rates
- Resource usage (CPU, GPU, memory)

### Logging

- Request/response logging
- Error logging
- Model loading events
- Training progress

### Health Checks

- `/api/health` endpoint
- Model availability checks
- Database connectivity checks

---

## Future Enhancements

1. **Multi-modal Support**: Image and audio input/output
2. **Streaming Responses**: Real-time response streaming
3. **Advanced RAG**: Hybrid search (keyword + vector)
4. **Model Serving**: Dedicated model serving infrastructure
5. **A/B Testing**: Model comparison and evaluation
6. **Analytics Dashboard**: Usage analytics and insights

---

## Performance Optimization

### Inference Optimization

- KV cache for multi-turn conversations
- Batch processing for multiple requests
- Model quantization (4-bit, 8-bit)

### RAG Optimization

- Embedding caching
- Approximate nearest neighbor search
- Document chunking strategies

### Training Optimization

- Gradient accumulation
- Mixed precision training
- Distributed training support

---

## Conclusion

This architecture provides a scalable, maintainable foundation for building intelligent chatbot systems. The modular design allows for easy extension and customization while maintaining performance and reliability.

