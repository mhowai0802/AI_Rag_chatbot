# Function Index

Quick reference guide for all functions in the AI Chatbot system.

## Core Chatbot (`src/core/chatbot.py`)

### Chatbot Class

| Function | Description | Parameters | Returns |
|----------|-------------|------------|---------|
| `__init__` | Initialize chatbot | `model_name`, `fine_tuned_path`, `use_ollama`, `use_rag` | None |
| `chat` | Main chat function | `user_input`, `max_tokens`, `temperature`, `use_rag_context` | `str` |
| `reset_conversation` | Reset conversation history | None | None |
| `get_conversation_history` | Get conversation history | None | `List[Dict[str, str]]` |
| `_load_model` | Load model and tokenizer | None | None |
| `_generate_with_ollama` | Generate with Ollama | `prompt`, `max_tokens`, `temperature` | `Optional[str]` |
| `_generate_with_huggingface` | Generate with HuggingFace | `prompt`, `max_tokens`, `temperature`, `use_cache` | `str` |
| `_format_conversation` | Format conversation prompt | `user_input`, `context` | `str` |
| `_detect_intent` | Detect user intent | `user_input` | `str` |
| `_get_system_prompt` | Get system prompt | None | `str` |

---

## RAG System (`src/rag/rag_system.py`)

### RAGSystem Class

| Function | Description | Parameters | Returns |
|----------|-------------|------------|---------|
| `__init__` | Initialize RAG system | `embedding_model`, `knowledge_base_dir`, `use_chroma` | None |
| `add_document` | Add document to knowledge base | `text`, `metadata` | None |
| `add_documents_from_file` | Add documents from JSON file | `file_path` | None |
| `retrieve` | Retrieve relevant documents | `query`, `top_k` | `List[Tuple[str, float, Dict]]` |
| `get_context` | Get formatted context | `query`, `top_k` | `str` |
| `get_collection_info` | Get collection information | None | `Dict` |
| `initialize_default_knowledge` | Initialize default knowledge | None | None |
| `_get_embedding` | Get text embedding | `text` | `List[float]` |
| `_simple_embedding` | Simple fallback embedding | `text` | `List[float]` |
| `_save_knowledge_base` | Save knowledge base | None | None |
| `_load_knowledge_base` | Load knowledge base | None | None |

---

## Content Generator (`src/content/content_generator.py`)

### ContentGenerator Class

| Function | Description | Parameters | Returns |
|----------|-------------|------------|---------|
| `__init__` | Initialize content generator | `model_name` | None |
| `generate_story` | Generate story | `prompt`, `style` | `str` |
| `generate_content` | Generate general content | `prompt`, `content_type` | `str` |
| `generate_article` | Generate article | `topic`, `length` | `str` |
| `generate_poem` | Generate poem | `theme`, `style` | `str` |
| `generate_dialogue` | Generate dialogue | `context`, `characters` | `str` |
| `enhance_text` | Enhance text | `text`, `enhancement_type` | `str` |
| `_extract_keywords` | Extract keywords | `text` | `List[str]` |
| `_generate_with_llm` | Generate with LLM | `prompt`, `max_tokens` | `str` |
| `_generate_template_based` | Template-based generation | `prompt` | `str` |

---

## Training (`src/training/`)

### Fine-tuning Functions

| Function | Description | Parameters | Returns |
|----------|-------------|------------|---------|
| `fine_tune_model` | Fine-tune model | `model_name`, `texts`, `output_dir`, `epochs`, `batch_size`, `learning_rate`, `max_length` | None |
| `load_and_prepare_data` | Load and prepare data | `data_path`, `data_type` | `List[str]` |
| `setup_model_and_tokenizer` | Setup model and tokenizer | `model_name`, `use_quantization` | `Tuple[Model, Tokenizer]` |
| `setup_lora` | Setup LoRA configuration | `model`, `r`, `lora_alpha`, `target_modules` | `Model` |

### Data Utilities (`src/training/data_utils.py`)

| Function | Description | Parameters | Returns |
|----------|-------------|------------|---------|
| `load_json_data` | Load JSON data | `file_path` | `List[Dict]` |
| `load_csv_data` | Load CSV data | `file_path`, `text_column` | `List[str]` |
| `prepare_chatbot_data` | Prepare chatbot data | `data`, `user_key`, `bot_key` | `List[str]` |
| `prepare_text_data` | Prepare text data | `data` | `List[str]` |
| `tokenize_dataset` | Tokenize dataset | `texts`, `tokenizer`, `max_length` | `Dataset` |
| `create_sample_dataset` | Create sample dataset | `output_path` | `List[Dict]` |

---

## API Endpoints (`api/main.py`)

### FastAPI Endpoints

| Endpoint | Method | Description | Request Body | Response |
|----------|--------|-------------|--------------|----------|
| `/` | GET | Root endpoint | None | `Dict` |
| `/api/health` | GET | Health check | None | `HealthResponse` |
| `/api/chat` | POST | Chat endpoint | `ChatRequest` | `ChatResponse` |
| `/api/generate` | POST | Generate endpoint | `GenerateRequest` | `GenerateResponse` |
| `/api/reload-model` | POST | Reload model | `model_path` | `Dict` |

---

## Quick Reference by Use Case

### Starting a Chatbot

```python
from src.core import Chatbot

chatbot = Chatbot(model_name="llama3.2", use_ollama=True, use_rag=True)
response = chatbot.chat("Hello!")
```

### Adding Knowledge to RAG

```python
from src.rag import RAGSystem

rag = RAGSystem()
rag.add_document("Text content", metadata={"source": "Book"})
context = rag.get_context("query", top_k=3)
```

### Generating Content

```python
from src.content import ContentGenerator

generator = ContentGenerator()
story = generator.generate_story("prompt")
article = generator.generate_article("topic", length="medium")
```

### Fine-tuning a Model

```python
from src.training.fine_tune import fine_tune_model, load_and_prepare_data

texts = load_and_prepare_data("data/train.json")
fine_tune_model(
    model_name="gpt2",
    texts=texts,
    output_dir="./models/fine_tuned",
    epochs=5
)
```

---

## Function Categories

### Model Management
- `Chatbot._load_model()`
- `setup_model_and_tokenizer()`
- `setup_lora()`

### Conversation Management
- `Chatbot.chat()`
- `Chatbot.reset_conversation()`
- `Chatbot.get_conversation_history()`
- `Chatbot._format_conversation()`

### RAG Operations
- `RAGSystem.add_document()`
- `RAGSystem.retrieve()`
- `RAGSystem.get_context()`
- `RAGSystem._get_embedding()`

### Content Generation
- `ContentGenerator.generate_story()`
- `ContentGenerator.generate_article()`
- `ContentGenerator.generate_poem()`
- `ContentGenerator.generate_content()`

### Data Processing
- `load_json_data()`
- `load_csv_data()`
- `prepare_chatbot_data()`
- `tokenize_dataset()`

### Training
- `fine_tune_model()`
- `load_and_prepare_data()`

---

## Common Patterns

### Pattern 1: Chatbot with RAG

```python
chatbot = Chatbot(use_rag=True)
if chatbot.rag_system:
    chatbot.rag_system.add_document("Knowledge text")
response = chatbot.chat("Question")
```

### Pattern 2: Content Generation

```python
generator = ContentGenerator()
content = generator.generate_content("prompt")
enhanced = generator.enhance_text(content)
```

### Pattern 3: Fine-tuning Pipeline

```python
texts = load_and_prepare_data("data.json")
fine_tune_model(model_name="gpt2", texts=texts, output_dir="./model")
```

### Pattern 4: RAG Retrieval

```python
rag = RAGSystem()
results = rag.retrieve("query", top_k=5)
for doc, score, meta in results:
    print(f"{score:.3f}: {doc[:100]}")
```

---

## Return Types

### Common Return Types

- `str`: Text responses, generated content
- `List[str]`: Lists of texts, tokens
- `List[Dict]`: Conversation history, data records
- `List[Tuple[str, float, Dict]]`: RAG retrieval results
- `Dict`: Configuration, metadata, responses
- `Optional[str]`: May return None on error
- `None`: Functions that perform actions without returning values

---

## Error Handling

Most functions may raise:
- `FileNotFoundError`: File paths not found
- `ImportError`: Missing dependencies
- `RuntimeError`: Model/API errors
- `ValueError`: Invalid parameters

Always wrap in try-except:
```python
try:
    response = chatbot.chat("Hello")
except Exception as e:
    print(f"Error: {e}")
```

