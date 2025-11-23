# API Reference Documentation

Complete API reference for all modules and functions in the AI Chatbot system.

## Table of Contents

1. [Core Chatbot Module](#core-chatbot-module)
2. [RAG System Module](#rag-system-module)
3. [Content Generator Module](#content-generator-module)
4. [Training Module](#training-module)
5. [Web API Endpoints](#web-api-endpoints)

---

## Core Chatbot Module

### `Chatbot` Class

Main chatbot class for inference with RAG support.

**Location:** `src/core/chatbot.py`

#### Constructor

```python
Chatbot(
    model_name: str = "llama2",
    fine_tuned_path: Optional[str] = None,
    use_ollama: bool = True,
    use_rag: bool = True
)
```

**Parameters:**
- `model_name` (str): Name of the model to use (e.g., "llama2", "llama3.2")
- `fine_tuned_path` (Optional[str]): Path to fine-tuned model weights
- `use_ollama` (bool): Whether to use Ollama for inference (default: True)
- `use_rag` (bool): Whether to enable RAG system (default: True)

**Example:**
```python
from src.core import Chatbot

chatbot = Chatbot(model_name="llama3.2", use_ollama=True, use_rag=True)
```

#### Methods

##### `chat(user_input, max_tokens=512, temperature=0.7, use_rag_context=True)`

Main chat function with RAG support.

**Parameters:**
- `user_input` (str): User's message
- `max_tokens` (int): Maximum tokens to generate (default: 512)
- `temperature` (float): Sampling temperature 0.0-1.0 (default: 0.7)
- `use_rag_context` (bool): Whether to use RAG context (default: True)

**Returns:**
- `str`: Assistant's response text

**Example:**
```python
response = chatbot.chat("What is artificial intelligence?")
print(response)
```

##### `reset_conversation()`

Reset conversation history and KV cache.

**Returns:** None

**Example:**
```python
chatbot.reset_conversation()
```

##### `get_conversation_history()`

Get conversation history.

**Returns:**
- `List[Dict[str, str]]`: List of conversation exchanges, each with 'user' and 'assistant' keys

**Example:**
```python
history = chatbot.get_conversation_history()
for exchange in history:
    print(f"User: {exchange['user']}")
    print(f"Assistant: {exchange['assistant']}")
```

---

## RAG System Module

### `RAGSystem` Class

Retrieval-Augmented Generation system for context-aware responses.

**Location:** `src/rag/rag_system.py`

#### Constructor

```python
RAGSystem(
    embedding_model: str = "nomic-embed-text",
    knowledge_base_dir: str = "knowledge_base",
    use_chroma: bool = True
)
```

**Parameters:**
- `embedding_model` (str): Embedding model name (default: "nomic-embed-text")
- `knowledge_base_dir` (str): Directory for knowledge base storage (default: "knowledge_base")
- `use_chroma` (bool): Whether to use ChromaDB (default: True)

**Example:**
```python
from src.rag import RAGSystem

rag = RAGSystem(use_chroma=True)
```

#### Methods

##### `add_document(text, metadata=None)`

Add a document to the knowledge base.

**Parameters:**
- `text` (str): Document text to add
- `metadata` (Dict, optional): Optional metadata dictionary

**Returns:** None

**Example:**
```python
rag.add_document(
    "Artificial intelligence is transforming industries.",
    metadata={"source": "Tech Article", "category": "AI"}
)
```

##### `add_documents_from_file(file_path)`

Add documents from a JSON file.

**Parameters:**
- `file_path` (str): Path to JSON file

**Returns:** None

**Example:**
```python
rag.add_documents_from_file("data/knowledge.json")
```

##### `retrieve(query, top_k=3)`

Retrieve relevant documents for a query.

**Parameters:**
- `query` (str): Query text
- `top_k` (int): Number of results to return (default: 3)

**Returns:**
- `List[Tuple[str, float, Dict]]`: List of tuples (document_text, similarity_score, metadata)

**Example:**
```python
results = rag.retrieve("What is machine learning?", top_k=5)
for doc, score, meta in results:
    print(f"Score: {score:.3f}")
    print(f"Text: {doc[:100]}...")
```

##### `get_context(query, top_k=3)`

Get formatted context string from retrieved documents.

**Parameters:**
- `query` (str): Query text
- `top_k` (int): Number of results to return (default: 3)

**Returns:**
- `str`: Formatted context string

**Example:**
```python
context = rag.get_context("Explain neural networks", top_k=3)
print(context)
```

##### `get_collection_info()`

Get information about the knowledge base.

**Returns:**
- `Dict`: Dictionary with collection information

**Example:**
```python
info = rag.get_collection_info()
print(f"Total documents: {info['total_documents']}")
print(f"Vector store: {info['vector_store']}")
```

##### `initialize_default_knowledge()`

Initialize with default knowledge about the chatbot system.

**Returns:** None

**Example:**
```python
rag.initialize_default_knowledge()
```

---

## Content Generator Module

### `ContentGenerator` Class

Class for generating engaging narratives and automated content.

**Location:** `src/content/content_generator.py`

#### Constructor

```python
ContentGenerator(model_name: str = "llama2")
```

**Parameters:**
- `model_name` (str): Model name for generation (default: "llama2")

**Example:**
```python
from src.content import ContentGenerator

generator = ContentGenerator(model_name="llama3.2")
```

#### Methods

##### `generate_story(prompt, style="narrative")`

Generate an engaging story/narrative based on prompt.

**Parameters:**
- `prompt` (str): Story prompt
- `style` (str): Story style (default: "narrative")

**Returns:**
- `str`: Generated story text

**Example:**
```python
story = generator.generate_story("a magical library")
print(story)
```

##### `generate_content(prompt, content_type="general")`

Generate automated content based on prompt.

**Parameters:**
- `prompt` (str): Content prompt
- `content_type` (str): Type of content (default: "general")

**Returns:**
- `str`: Generated content text

**Example:**
```python
content = generator.generate_content("artificial intelligence")
print(content)
```

##### `generate_article(topic, length="medium")`

Generate a structured article.

**Parameters:**
- `topic` (str): Article topic
- `length` (str): Article length - "short", "medium", or "long" (default: "medium")

**Returns:**
- `str`: Generated article text

**Example:**
```python
article = generator.generate_article("Climate Change", length="long")
print(article)
```

##### `generate_poem(theme, style="free verse")`

Generate a poem.

**Parameters:**
- `theme` (str): Poem theme
- `style` (str): Poem style (default: "free verse")

**Returns:**
- `str`: Generated poem text

**Example:**
```python
poem = generator.generate_poem("friendship", style="haiku")
print(poem)
```

##### `generate_dialogue(context, characters=None)`

Generate dialogue between characters.

**Parameters:**
- `context` (str): Dialogue context
- `characters` (List[str], optional): List of character names

**Returns:**
- `str`: Generated dialogue text

**Example:**
```python
dialogue = generator.generate_dialogue(
    "Two friends meeting after years",
    characters=["Alice", "Bob"]
)
print(dialogue)
```

##### `enhance_text(text, enhancement_type="general")`

Enhance existing text to be more engaging.

**Parameters:**
- `text` (str): Text to enhance
- `enhancement_type` (str): Type of enhancement (default: "general")

**Returns:**
- `str`: Enhanced text

**Example:**
```python
enhanced = generator.enhance_text("This is a simple text.")
print(enhanced)
```

---

## Training Module

### Fine-tuning Functions

**Location:** `src/training/`

#### `fine_tune_model(...)`

Fine-tune a language model on custom data.

**Parameters:**
- `model_name` (str): Base model name
- `texts` (List[str]): Training texts
- `output_dir` (str): Output directory for fine-tuned model
- `epochs` (int): Number of training epochs
- `batch_size` (int): Training batch size
- `learning_rate` (float): Learning rate
- `max_length` (int): Maximum sequence length

**Example:**
```python
from src.training.fine_tune import fine_tune_model

fine_tune_model(
    model_name="gpt2",
    texts=training_texts,
    output_dir="./models/fine_tuned",
    epochs=5,
    batch_size=4,
    learning_rate=5e-5,
    max_length=512
)
```

#### `load_and_prepare_data(data_path, data_type="chatbot")`

Load and prepare training data.

**Parameters:**
- `data_path` (str): Path to training data file
- `data_type` (str): Type of data - "chatbot" or "text" (default: "chatbot")

**Returns:**
- `List[str]`: Prepared training texts

**Example:**
```python
from src.training.fine_tune import load_and_prepare_data

texts = load_and_prepare_data("data/train.json", data_type="chatbot")
```

---

## Web API Endpoints

### FastAPI Backend

**Location:** `api/main.py`

#### `POST /api/chat`

Chatbot endpoint for conversational interactions.

**Request Body:**
```json
{
    "message": "What is artificial intelligence?",
    "context": "optional context string"
}
```

**Response:**
```json
{
    "response": "Artificial intelligence is..."
}
```

#### `POST /api/generate`

Content generation endpoint.

**Request Body:**
```json
{
    "prompt": "Write about machine learning",
    "max_length": 512,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50
}
```

**Response:**
```json
{
    "generated_text": "Machine learning is..."
}
```

#### `GET /api/health`

Health check endpoint.

**Response:**
```json
{
    "status": "healthy",
    "model_loaded": true
}
```

#### `POST /api/reload-model`

Reload the model with optional new path.

**Request Body:**
```json
{
    "model_path": "optional/path/to/model"
}
```

**Response:**
```json
{
    "message": "Model reloaded successfully from path"
}
```

---

## Usage Examples

### Complete Chatbot Example

```python
from src.core import Chatbot
from src.rag import RAGSystem

# Initialize chatbot
chatbot = Chatbot(
    model_name="llama3.2",
    use_ollama=True,
    use_rag=True
)

# Add knowledge to RAG system
if chatbot.rag_system:
    chatbot.rag_system.add_document(
        "Python is a high-level programming language.",
        metadata={"source": "Programming Guide"}
    )

# Chat with the bot
response = chatbot.chat("What is Python?")
print(response)

# Get conversation history
history = chatbot.get_conversation_history()
for exchange in history:
    print(f"User: {exchange['user']}")
    print(f"Assistant: {exchange['assistant']}")
```

### Content Generation Example

```python
from src.content import ContentGenerator

generator = ContentGenerator(model_name="llama3.2")

# Generate story
story = generator.generate_story("a space adventure")
print(story)

# Generate article
article = generator.generate_article("The Future of AI", length="medium")
print(article)

# Generate poem
poem = generator.generate_poem("nature", style="haiku")
print(poem)
```

### RAG System Example

```python
from src.rag import RAGSystem

# Initialize RAG system
rag = RAGSystem(use_chroma=True)

# Add documents
rag.add_document(
    "Machine learning is a subset of AI.",
    metadata={"category": "AI", "source": "Textbook"}
)

rag.add_document(
    "Deep learning uses neural networks.",
    metadata={"category": "AI", "source": "Research Paper"}
)

# Retrieve relevant documents
results = rag.retrieve("What is machine learning?", top_k=2)
for doc, score, meta in results:
    print(f"Relevance: {score:.3f}")
    print(f"Document: {doc}")
    print(f"Source: {meta.get('source', 'Unknown')}")
    print()

# Get formatted context
context = rag.get_context("Explain neural networks")
print(context)
```

---

## Error Handling

All functions may raise exceptions. Common exceptions:

- `ImportError`: Required dependencies not installed
- `FileNotFoundError`: File paths not found
- `RuntimeError`: Model loading or generation errors
- `ValueError`: Invalid parameters

**Example:**
```python
try:
    chatbot = Chatbot(model_name="llama3.2")
    response = chatbot.chat("Hello")
except Exception as e:
    print(f"Error: {e}")
```

---

## Notes

- All string parameters should be non-empty
- Model names must match available Ollama models or HuggingFace model IDs
- RAG system requires Ollama for embeddings
- Content generation falls back to template-based generation if LLM unavailable
- Conversation history is limited to last 10 exchanges

