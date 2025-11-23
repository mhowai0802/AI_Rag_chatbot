# Project Setup Guide

Complete guide for setting up and running this project on a new computer.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [System Requirements](#system-requirements)
3. [Installation Steps](#installation-steps)
4. [Configuration](#configuration)
5. [Running the Project](#running-the-project)
6. [Verification](#verification)
7. [Troubleshooting](#troubleshooting)
8. [Project Structure](#project-structure)

---

## Prerequisites

### Required Software

1. **Python 3.8 or higher**
   - Check version: `python3 --version`
   - Download: https://www.python.org/downloads/

2. **Git** (if cloning from repository)
   - Check: `git --version`
   - Download: https://git-scm.com/downloads

3. **Ollama** (for LLM inference)
   - macOS: `brew install ollama`
   - Linux: `curl -fsSL https://ollama.com/install.sh | sh`
   - Windows: Download from https://ollama.com
   - Verify: `ollama --version`

### Optional but Recommended

- **CUDA-capable GPU** (for faster inference and training)
- **8GB+ RAM** (16GB+ recommended for model training)
- **10GB+ free disk space** (for models and dependencies)

---

## System Requirements

### Minimum Requirements
- **OS**: macOS, Linux, or Windows
- **Python**: 3.8+
- **RAM**: 4GB (8GB+ recommended)
- **Disk Space**: 5GB free
- **Internet**: Required for initial setup (downloading dependencies and models)

### Recommended Requirements
- **OS**: macOS or Linux
- **Python**: 3.10+
- **RAM**: 16GB+
- **Disk Space**: 20GB+ free
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended)

---

## Installation Steps

### Step 1: Clone or Download the Project

If you have the project in a Git repository:
```bash
git clone <repository-url>
cd Interview
```

If you have the project files directly, navigate to the project directory:
```bash
cd /path/to/Interview
```

### Step 2: Install Ollama (if not already installed)

**macOS:**
```bash
brew install ollama
```

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
Download and install from https://ollama.com

**Start Ollama service:**
```bash
ollama serve
```

**Pull required models:**
```bash
# Pull the main LLM model (required)
ollama pull llama3.2

# Pull the embedding model for RAG system (required)
ollama pull text2vec3-small
```

**Note:** The project uses `llama3.2` as the primary LLM and `text2vec3-small` for RAG embeddings. Make sure both models are downloaded.

### Step 3: Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate

# On Windows:
# venv\Scripts\activate
```

### Step 4: Install Python Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt

# Install additional dependencies (if needed)
pip install fastapi uvicorn pydantic
```

**Note:** If `fastapi` and `uvicorn` are not in `requirements.txt`, install them:
```bash
pip install fastapi uvicorn pydantic
```

### Step 5: Download NLTK Data

```bash
python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('stopwords', quiet=True)"
```

### Step 6: Download spaCy Model (Optional)

```bash
python -m spacy download en_core_web_sm
```

### Step 7: Pull Embedding Model for RAG System

The RAG (Retrieval-Augmented Generation) system requires an embedding model:

```bash
# Pull the embedding model (text2vec3-small)
ollama pull text2vec3-small
```

**Alternative embedding models** (if text2vec3-small is unavailable):
```bash
ollama pull bge-small
# or
ollama pull nomic-embed-text
```

### Step 8: Setup Knowledge Base (RAG System)

The knowledge base directory (`knowledge_base/`) will be created automatically when you first run the application. It includes:
- `chroma_db/` - ChromaDB vector database storage (primary)
- `documents.json` - File-based document storage (fallback)
- `vector_store.pkl` - File-based vector embeddings (fallback)

**RAG System Details:**
- **Vector Store**: ChromaDB (primary), file-based (fallback)
- **Embedding Model**: text2vec3-small (384-dimensional embeddings)
- **Chunking**: 1000 characters per chunk
- **Retrieval**: Top-3 most similar documents (cosine similarity)

The RAG system will automatically initialize with default finance knowledge on first run if the knowledge base is empty.

---

## Configuration

### Environment Variables (Optional)

Create a `.env` file in the project root (optional, defaults are provided):

```bash
# Model Configuration
MODEL_NAME=gpt2
MODEL_PATH=models/finance_chatbot
MAX_LENGTH=512
TEMPERATURE=0.7
TOP_P=0.9
TOP_K=50

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000

# Device Configuration
DEVICE=cpu  # Use "cuda" if GPU available
```

### Configuration File

The main configuration is in `config/config.py`. Default values are:
- **Model Name**: `gpt2` (defaults to `llama3.2` when using Ollama)
- **Model Path**: `models/finance_chatbot` (for fine-tuned models)
- **API Port**: 8000
- **Device**: CPU (change to CUDA if GPU available)
- **Max Length**: 512 tokens
- **Temperature**: 0.7
- **Top-p**: 0.9
- **Top-k**: 50

**RAG System Configuration:**
- **Embedding Model**: `text2vec3-small` (via Ollama)
- **Vector Store**: ChromaDB (primary), file-based (fallback)
- **HyDE**: Disabled by default (can be enabled for improved retrieval)
- **Knowledge Base Directory**: `knowledge_base/`

---

## Running the Project

### Option 1: Using Setup Script (Recommended)

```bash
# Make script executable (macOS/Linux)
chmod +x scripts/setup.sh

# Run setup script
./scripts/setup.sh
```

### Option 2: Manual Setup

Follow the installation steps above, then proceed to running.

### Running Different Components

#### 1. FastAPI Backend (REST API)

```bash
# Activate virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Navigate to project root
cd /path/to/Interview

# Run FastAPI backend
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Or use the script
./scripts/start_backend.sh
```

**Access API:**
- API: http://localhost:8000
- API Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/api/health

#### 2. Streamlit Frontend (Finance Chatbot)

```bash
# Activate virtual environment
source venv/bin/activate

# Run Streamlit app
streamlit run web/streamlit/finance_app.py

# Or use the script
./scripts/start_finance_chatbot.sh
```

**Access Frontend:** http://localhost:8501

#### 3. Flask Web Application

```bash
# Activate virtual environment
source venv/bin/activate

# Run Flask app
python web/flask/app.py

# Or use the script
./scripts/start_frontend.sh
```

**Access Frontend:** http://localhost:5000

#### 4. Command Line Inference

```bash
# Activate virtual environment
source venv/bin/activate

# Run inference script
python scripts/inference.py --model llama3.2
```

#### 5. Fine-tuning Model

```bash
# Activate virtual environment
source venv/bin/activate

# Run fine-tuning
python scripts/finetune.py --model llama3.2 --data data/finance/finance_training_data.json
```

### Running Multiple Services

**Start Backend and Frontend together:**

```bash
# Terminal 1: Start FastAPI backend
source venv/bin/activate
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: Start Streamlit frontend
source venv/bin/activate
streamlit run web/streamlit/finance_app.py
```

**Or use the restart script:**
```bash
./scripts/restart_services.sh
```

---

## Verification

### 1. Check Python Installation

```bash
python3 --version
# Should show Python 3.8 or higher
```

### 2. Check Virtual Environment

```bash
which python  # Should point to venv/bin/python
pip list      # Should show installed packages
```

### 3. Check Ollama and Models

```bash
ollama --version
ollama list   # Should show downloaded models

# Verify required models are available
ollama list | grep llama3.2      # Should show llama3.2
ollama list | grep text2vec3-small  # Should show text2vec3-small

# Test Ollama is running
ollama run llama3.2 "Hello"
```

### 4. Test API Endpoint

```bash
# Start the backend
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# In another terminal, test health endpoint
curl http://localhost:8000/api/health

# Expected response:
# {"status":"healthy","model_loaded":true}
```

### 5. Test Chatbot

```bash
# Run inference script
python scripts/inference.py --model llama3.2

# Or test via API
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello, how are you?"}'
```

### 6. Test Frontend

1. Start backend: `uvicorn api.main:app --reload --host 0.0.0.0 --port 8000`
2. Start frontend: `streamlit run web/streamlit/finance_app.py`
3. Open browser: http://localhost:8501
4. Try asking a question in the chat interface

---

## Troubleshooting

### Common Issues

#### 1. Python Version Error

**Problem:** `python3: command not found` or version too old

**Solution:**
```bash
# Check Python version
python3 --version

# Install Python 3.8+ if needed
# macOS: brew install python3
# Linux: sudo apt-get install python3.8
```

#### 2. Virtual Environment Issues

**Problem:** Packages not found after installation

**Solution:**
```bash
# Make sure virtual environment is activated
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Verify you're using venv Python
which python  # Should show venv/bin/python

# Reinstall dependencies
pip install -r requirements.txt
```

#### 3. Ollama Not Found

**Problem:** `ollama: command not found`

**Solution:**
```bash
# Install Ollama (see Step 2 in Installation)
# macOS: brew install ollama
# Linux: curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama service
ollama serve

# Pull required model
ollama pull llama3.2
```

#### 4. Model Not Found

**Problem:** Model loading errors

**Solution:**
```bash
# Check if model exists
ls models/finance_chatbot/

# If not, run fine-tuning first
python scripts/finetune.py --model llama3.2 --data data/finance/finance_training_data.json

# Or use Ollama models instead
# Update config to use Ollama
```

#### 5. Port Already in Use

**Problem:** `Address already in use` error

**Solution:**
```bash
# Find process using port 8000
lsof -ti:8000  # macOS/Linux
netstat -ano | findstr :8000  # Windows

# Kill the process
kill -9 <PID>  # macOS/Linux
taskkill /PID <PID> /F  # Windows

# Or use different port
uvicorn api.main:app --reload --host 0.0.0.0 --port 8001
```

#### 6. Import Errors

**Problem:** `ModuleNotFoundError` or `ImportError`

**Solution:**
```bash
# Make sure virtual environment is activated
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt

# Install missing packages
pip install fastapi uvicorn pydantic  # If missing
```

#### 7. NLTK Data Missing

**Problem:** `NLTK data not found`

**Solution:**
```bash
python3 -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

#### 8. ChromaDB/RAG System Issues

**Problem:** Vector database errors or RAG system not working

**Solution:**
```bash
# Delete and recreate knowledge base
rm -rf knowledge_base/chroma_db/*
# The system will recreate it on next run

# Or use the clear script
python scripts/clear_chromadb.py
```

**Problem:** Embedding model not found

**Solution:**
```bash
# Pull the required embedding model
ollama pull text2vec3-small

# Verify it's available
ollama list | grep text2vec3-small
```

**Problem:** RAG system not initializing

**Solution:**
```bash
# Check if ChromaDB is installed
pip show chromadb

# Reinstall if needed
pip install --upgrade chromadb

# Check if Ollama is running
ollama list
```

#### 9. GPU/CUDA Issues

**Problem:** CUDA not available or GPU not detected

**Solution:**
```bash
# Check if CUDA is available
python -c "import torch; print(torch.cuda.is_available())"

# If False, install CUDA-enabled PyTorch
# Visit: https://pytorch.org/get-started/locally/

# Or use CPU mode (default)
# Set DEVICE=cpu in config
```

#### 10. Memory Issues

**Problem:** Out of memory errors

**Solution:**
```bash
# Use smaller models
# Use quantization (4-bit, 8-bit)
# Reduce batch size
# Use CPU instead of GPU
```

#### 11. PDF Upload Issues

**Problem:** PDF files not processing in Streamlit frontend

**Solution:**
```bash
# Ensure PyPDF2 is installed
pip install PyPDF2

# Verify installation
python -c "import PyPDF2; print('PyPDF2 installed')"
```

#### 12. API Connection Issues

**Problem:** Frontend cannot connect to backend API

**Solution:**
```bash
# Verify backend is running
curl http://localhost:8000/api/health

# Check if port 8000 is accessible
lsof -ti:8000  # macOS/Linux

# Update API URL in Streamlit sidebar if backend is on different port
# Default: http://localhost:8000
```

### Getting Help

1. **Check Logs:**
   - Backend logs: Check terminal output
   - Frontend logs: Check browser console
   - Application logs: Check `*.log` files if any

2. **Verify Installation:**
   ```bash
   # Run verification steps above
   python3 --version
   pip list
   ollama list
   ```

3. **Check Documentation:**
   - `docs/README.md` - Documentation index
   - `docs/DEVELOPER_GUIDE.md` - Developer guide
   - `docs/ARCHITECTURE.md` - Architecture details

4. **Test Components Individually:**
   - Test API: `curl http://localhost:8000/api/health`
   - Test Ollama: `ollama run llama3.2`
   - Test Python: `python -c "import torch; print('OK')"`

---

## Project Structure

```
Interview/
├── api/                    # FastAPI REST API backend
│   ├── main.py            # API endpoints and routes
│   ├── models.py          # Model wrapper and management
│   └── config.py          # API configuration
├── config/                 # Configuration files
│   └── config.py          # Main app configuration
├── data/                   # Data files
│   └── finance/           # Finance training data
│       └── finance_training_data.json
├── docs/                   # Documentation
│   ├── README.md          # Documentation index
│   ├── API_REFERENCE.md   # API documentation
│   ├── DEVELOPER_GUIDE.md # Developer guide
│   ├── ARCHITECTURE.md    # Architecture docs
│   └── FUNCTION_INDEX.md  # Function reference
├── knowledge_base/         # RAG knowledge base
│   ├── chroma_db/         # ChromaDB vector database (primary)
│   ├── documents.json     # File-based document storage (fallback)
│   └── vector_store.pkl   # File-based embeddings (fallback)
├── scripts/                # Utility scripts
│   ├── setup.sh           # Setup script
│   ├── finetune.py        # Fine-tuning script
│   ├── inference.py       # Inference script
│   ├── inference_optimized.py  # Optimized inference
│   ├── start_backend.sh   # Start FastAPI backend
│   ├── start_frontend.sh  # Start Flask frontend
│   ├── start_finance_chatbot.sh  # Start Streamlit app
│   ├── restart_services.sh # Restart all services
│   ├── clear_chromadb.py  # Clear ChromaDB
│   └── RUN_COMMANDS.sh    # Command reference
├── src/                    # Source code
│   ├── core/              # Core chatbot functionality
│   │   └── chatbot.py     # Main Chatbot class
│   ├── rag/               # RAG system implementations
│   │   ├── rag_system.py  # Main RAG system (ChromaDB)
│   │   ├── rag_system_chroma.py  # ChromaDB implementation
│   │   └── rag_system_qdrant.py   # Qdrant implementation
│   ├── content/           # Content generation
│   │   └── content_generator.py
│   └── training/         # Training utilities
│       ├── finance_fine_tune.py  # Fine-tuning script
│       ├── data_utils.py  # Data utilities
│       └── finance_data_collector.py
├── templates/             # HTML templates (Flask)
│   ├── index.html
│   └── tech_flow.html
├── web/                   # Web interfaces
│   ├── flask/            # Flask web application
│   │   └── app.py
│   └── streamlit/        # Streamlit applications
│       ├── app.py        # Basic Streamlit app
│       └── finance_app.py  # Finance chatbot UI (main)
├── venv/                  # Virtual environment (not in git)
├── requirements.txt       # Python dependencies
├── SETUP_GUIDE.md         # This file
└── .gitignore            # Git ignore rules
```

---

## Quick Start Summary

For experienced users, here's the quick setup:

```bash
# 1. Install Ollama
brew install ollama  # macOS
# or: curl -fsSL https://ollama.com/install.sh | sh  # Linux

# 2. Start Ollama service (if not running automatically)
ollama serve

# 3. Pull required models
ollama pull llama3.2          # Main LLM model
ollama pull text2vec3-small    # Embedding model for RAG

# 4. Setup Python environment
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 5. Download NLTK data
python3 -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# 6. Run backend (Terminal 1)
source venv/bin/activate
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# 7. Run frontend (Terminal 2)
source venv/bin/activate
streamlit run web/streamlit/finance_app.py
```

**Access Points:**
- **Backend API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Streamlit Frontend**: http://localhost:8501

---

## Next Steps

After setup:

1. **Explore the API:**
   - Visit http://localhost:8000/docs for interactive API documentation
   - Test endpoints using the Swagger UI

2. **Try the Frontend:**
   - Open http://localhost:8501
   - Chat with the finance chatbot
   - Explore different tabs

3. **Read Documentation:**
   - `docs/README.md` - Start here
   - `docs/DEVELOPER_GUIDE.md` - Development guide
   - `docs/API_REFERENCE.md` - API details

4. **Fine-tune Models:**
   - Prepare your training data
   - Run fine-tuning script
   - Test with your custom model

5. **Customize:**
   - Modify `config/config.py` for settings
   - Add your own data to `data/`
   - Extend functionality in `src/`

---

## Additional Resources

- **Ollama Documentation:** https://ollama.com/docs
- **FastAPI Documentation:** https://fastapi.tiangolo.com
- **Streamlit Documentation:** https://docs.streamlit.io
- **PyTorch Documentation:** https://pytorch.org/docs
- **HuggingFace Transformers:** https://huggingface.co/docs/transformers

---

## Support

If you encounter issues not covered here:

1. Check the troubleshooting section above
2. Review `docs/DEVELOPER_GUIDE.md` for detailed information
3. Check logs for error messages
4. Verify all prerequisites are installed correctly

---

## Key Features

- **Finance-focused Chatbot**: Specialized for finance, stocks, markets, and economics
- **RAG System**: Retrieval-Augmented Generation with ChromaDB vector store
- **Multiple Interfaces**: Streamlit (recommended), Flask web app, and REST API
- **Ollama Integration**: Uses Ollama for LLM inference (llama3.2) and embeddings (text2vec3-small)
- **PDF Support**: Upload and process PDF documents to enhance knowledge base
- **KV Cache**: Optimized conversation handling with key-value caching
- **Fine-tuning Support**: Tools for fine-tuning models on finance data

## Technology Stack

- **Backend**: FastAPI (REST API)
- **Frontend**: Streamlit (primary), Flask (alternative)
- **LLM**: Ollama (llama3.2)
- **Embeddings**: Ollama (text2vec3-small)
- **Vector Store**: ChromaDB (primary), file-based (fallback)
- **ML Framework**: PyTorch, Transformers, PEFT (LoRA)
- **NLP**: NLTK, spaCy

---

**Last Updated:** December 2024
**Project Version:** 1.0.0

