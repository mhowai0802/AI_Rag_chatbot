# Developer Guide

Complete guide for developers working on the AI Chatbot system.

## Table of Contents

1. [Project Structure](#project-structure)
2. [Getting Started](#getting-started)
3. [Architecture Overview](#architecture-overview)
4. [Development Workflow](#development-workflow)
5. [Adding New Features](#adding-new-features)
6. [Testing](#testing)
7. [Code Style](#code-style)
8. [Troubleshooting](#troubleshooting)

---

## Project Structure

```
Interview/
├── src/                          # Core source code
│   ├── core/                     # Core chatbot modules
│   │   ├── __init__.py
│   │   ├── chatbot.py           # Main Chatbot class
│   │   └── chatbot_optimized.py  # Optimized chatbot with KV cache
│   ├── rag/                      # RAG system
│   │   ├── __init__.py
│   │   ├── rag_system.py        # Main RAG system
│   │   └── rag_system_chroma.py # ChromaDB-specific RAG
│   ├── content/                  # Content generation
│   │   ├── __init__.py
│   │   └── content_generator.py  # Content generation module
│   └── training/                 # Training utilities
│       ├── __init__.py
│       ├── fine_tune.py          # Fine-tuning functions
│       ├── data_utils.py         # Data preprocessing
│       └── finance_data_collector.py  # Finance data collection
├── api/                          # API endpoints
│   └── main.py                   # FastAPI application
├── web/                          # Web interfaces
│   ├── flask/                    # Flask web app
│   │   └── app.py
│   └── streamlit/                # Streamlit apps
│       ├── app.py                # Main Streamlit app
│       └── finance_app.py        # Finance chatbot UI
├── scripts/                      # Utility scripts
│   ├── finetune.py               # Fine-tuning script
│   ├── inference.py              # Inference script
│   └── *.sh                      # Shell scripts
├── docs/                         # Documentation
│   ├── API_REFERENCE.md          # API documentation
│   ├── DEVELOPER_GUIDE.md        # This file
│   └── ARCHITECTURE.md           # Architecture documentation
├── config/                       # Configuration files
│   └── config.py                 # Configuration settings
├── data/                         # Data files
│   └── finance/                  # Finance-specific data
├── knowledge_base/               # RAG knowledge base
├── models/                       # Trained models
├── templates/                    # HTML templates
├── tests/                        # Test files
├── requirements.txt              # Python dependencies
└── README.md                     # Main README
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Ollama installed and running
- CUDA-capable GPU (recommended for fine-tuning)

### Installation

1. **Clone the repository** (if applicable)

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Install Ollama:**
```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh
```

5. **Pull a model:**
```bash
ollama pull llama3.2
```

6. **Download spaCy model (optional):**
```bash
python -m spacy download en_core_web_sm
```

### Quick Start

```python
from src.core import Chatbot

# Initialize chatbot
chatbot = Chatbot(model_name="llama3.2", use_ollama=True, use_rag=True)

# Chat
response = chatbot.chat("Hello!")
print(response)
```

---

## Architecture Overview

### System Components

1. **Core Chatbot (`src/core/`)**
   - Main inference engine
   - Conversation management
   - Model loading (Ollama/HuggingFace)

2. **RAG System (`src/rag/`)**
   - Document storage and retrieval
   - Vector embeddings
   - Context augmentation

3. **Content Generator (`src/content/`)**
   - Story generation
   - Article generation
   - Creative content

4. **Training (`src/training/`)**
   - Fine-tuning utilities
   - Data preprocessing
   - Model training

5. **API Layer (`api/`)**
   - FastAPI endpoints
   - REST API interface

6. **Web Interfaces (`web/`)**
   - Flask web app
   - Streamlit interfaces

### Data Flow

```
User Input → Chatbot → RAG System (optional) → LLM → Response
                ↓
         Content Generator (if intent detected)
```

### Model Loading

1. **Ollama (default):**
   - Checks for model availability
   - Pulls model if not found
   - Uses Ollama API for inference

2. **HuggingFace (fallback):**
   - Loads model from HuggingFace Hub
   - Supports fine-tuned models
   - Uses PyTorch for inference

---

## Development Workflow

### 1. Setting Up Development Environment

```bash
# Clone repository
git clone <repository-url>
cd Interview

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest black flake8 mypy
```

### 2. Making Changes

1. **Create a feature branch:**
```bash
git checkout -b feature/your-feature-name
```

2. **Make your changes:**
   - Follow code style guidelines
   - Add docstrings to new functions
   - Write tests for new features

3. **Test your changes:**
```bash
# Run tests
pytest tests/

# Check code style
black --check src/
flake8 src/

# Type checking
mypy src/
```

4. **Commit changes:**
```bash
git add .
git commit -m "Add feature: description"
```

### 3. Running the Application

**Streamlit:**
```bash
streamlit run web/streamlit/app.py
```

**Flask:**
```bash
python web/flask/app.py
```

**FastAPI:**
```bash
uvicorn api.main:app --reload
```

---

## Adding New Features

### Adding a New Content Type

1. **Add method to `ContentGenerator`:**
```python
# src/content/content_generator.py

def generate_new_type(self, prompt: str, param: str = "default") -> str:
    """
    Generate new content type.
    
    Args:
        prompt: Content prompt
        param: Optional parameter
        
    Returns:
        Generated content text
    """
    # Implementation
    pass
```

2. **Update intent detection in `Chatbot`:**
```python
# src/core/chatbot.py

def _detect_intent(self, user_input: str) -> str:
    # Add new intent detection logic
    if 'new_type' in user_input.lower():
        return 'new_type'
    # ... existing code
```

3. **Add handler in `chat()` method:**
```python
if intent == 'new_type' and self.content_generator:
    response = self.content_generator.generate_new_type(user_input)
```

### Adding a New RAG Feature

1. **Add method to `RAGSystem`:**
```python
# src/rag/rag_system.py

def new_rag_feature(self, query: str) -> str:
    """
    New RAG feature description.
    
    Args:
        query: Query string
        
    Returns:
        Result string
    """
    # Implementation
    pass
```

2. **Update `Chatbot` to use new feature:**
```python
# src/core/chatbot.py

if self.use_rag and self.rag_system:
    result = self.rag_system.new_rag_feature(user_input)
```

### Adding a New API Endpoint

1. **Add endpoint to FastAPI app:**
```python
# api/main.py

@app.post("/api/new-endpoint")
async def new_endpoint(request: NewRequest):
    """
    New endpoint description.
    
    Args:
        request: Request model
        
    Returns:
        Response model
    """
    # Implementation
    pass
```

2. **Add request/response models:**
```python
class NewRequest(BaseModel):
    field: str

class NewResponse(BaseModel):
    result: str
```

---

## Testing

### Writing Tests

Create test files in `tests/` directory:

```python
# tests/test_chatbot.py

import pytest
from src.core import Chatbot

def test_chatbot_initialization():
    """Test chatbot initialization."""
    chatbot = Chatbot(model_name="llama3.2")
    assert chatbot.model_name == "llama3.2"
    assert chatbot.use_ollama == True

def test_chat_function():
    """Test chat function."""
    chatbot = Chatbot(model_name="llama3.2")
    response = chatbot.chat("Hello")
    assert isinstance(response, str)
    assert len(response) > 0
```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_chatbot.py

# Run with coverage
pytest --cov=src tests/
```

---

## Code Style

### Python Style Guide

Follow PEP 8 style guide:

- Use 4 spaces for indentation
- Maximum line length: 100 characters
- Use descriptive variable names
- Add docstrings to all functions and classes

### Docstring Format

Use Google-style docstrings:

```python
def function_name(param1: str, param2: int = 0) -> str:
    """
    Brief description of function.
    
    Longer description if needed. Can span multiple lines.
    
    Args:
        param1: Description of param1
        param2: Description of param2 (default: 0)
        
    Returns:
        Description of return value
        
    Raises:
        ValueError: When param1 is empty
        
    Example:
        >>> result = function_name("test", 5)
        >>> print(result)
        "test5"
    """
    pass
```

### Type Hints

Always use type hints:

```python
from typing import List, Optional, Dict

def process_data(
    items: List[str],
    config: Optional[Dict[str, str]] = None
) -> List[str]:
    """Process data with optional configuration."""
    pass
```

### Code Formatting

Use `black` for formatting:

```bash
black src/
```

Use `flake8` for linting:

```bash
flake8 src/
```

---

## Troubleshooting

### Common Issues

#### 1. Ollama Not Found

**Error:** `Ollama not available`

**Solution:**
```bash
# Install Ollama
brew install ollama  # macOS
# or
curl -fsSL https://ollama.com/install.sh | sh  # Linux

# Start Ollama service
ollama serve

# Pull model
ollama pull llama3.2
```

#### 2. Model Not Loading

**Error:** `Error loading HuggingFace model`

**Solution:**
- Check model name is correct
- Ensure internet connection for HuggingFace Hub
- Try using Ollama instead: `use_ollama=True`

#### 3. RAG System Not Working

**Error:** `RAG system not available`

**Solution:**
```bash
# Install ChromaDB
pip install chromadb

# Check Ollama is running
ollama list
```

#### 4. Import Errors

**Error:** `ModuleNotFoundError`

**Solution:**
```bash
# Ensure you're in the project root
cd /path/to/Interview

# Install dependencies
pip install -r requirements.txt

# Check Python path
python -c "import sys; print(sys.path)"
```

#### 5. CUDA Out of Memory

**Error:** `CUDA out of memory`

**Solution:**
- Reduce batch size
- Use quantization: `use_quantization=True`
- Use smaller model
- Use CPU instead: `device="cpu"`

---

## Best Practices

1. **Always use type hints**
2. **Write docstrings for all functions**
3. **Handle errors gracefully**
4. **Test your code before committing**
5. **Follow the existing code style**
6. **Update documentation when adding features**
7. **Use meaningful variable names**
8. **Keep functions focused and small**
9. **Add comments for complex logic**
10. **Write tests for new features**

---

## Resources

- [Ollama Documentation](https://ollama.ai/docs)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [PEP 8 Style Guide](https://pep8.org/)

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Write tests
5. Update documentation
6. Submit a pull request

---

## Support

For questions or issues:
- Check the [API Reference](API_REFERENCE.md)
- Review [Architecture Documentation](ARCHITECTURE.md)
- Open an issue on GitHub
- Contact the development team

