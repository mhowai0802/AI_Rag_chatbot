# Documentation Index

Welcome to the AI Chatbot System documentation!

## Quick Links

- **[API Reference](API_REFERENCE.md)** - Complete API documentation for all modules and functions
- **[Developer Guide](DEVELOPER_GUIDE.md)** - Guide for developers working on the system
- **[Architecture](ARCHITECTURE.md)** - System architecture and design documentation
- **[Function Index](FUNCTION_INDEX.md)** - Quick reference for all functions

---

## Documentation Overview

### API Reference

Complete documentation of all modules, classes, and functions:
- Core Chatbot Module
- RAG System Module
- Content Generator Module
- Training Module
- Web API Endpoints

**[Read API Reference →](API_REFERENCE.md)**

### Developer Guide

Guide for developers:
- Project structure
- Getting started
- Development workflow
- Adding new features
- Testing
- Code style
- Troubleshooting

**[Read Developer Guide →](DEVELOPER_GUIDE.md)**

### Architecture Documentation

System architecture details:
- Component architecture
- Data flow
- Technology stack
- Deployment architecture
- Scalability considerations

**[Read Architecture Docs →](ARCHITECTURE.md)**

### Function Index

Quick reference for all functions:
- Function signatures
- Parameters and return types
- Common patterns
- Use case examples

**[Read Function Index →](FUNCTION_INDEX.md)**

---

## Getting Started

1. **New to the project?** Start with the [Developer Guide](DEVELOPER_GUIDE.md)
2. **Looking for a specific function?** Check the [Function Index](FUNCTION_INDEX.md)
3. **Need API details?** See the [API Reference](API_REFERENCE.md)
4. **Understanding the system?** Read the [Architecture](ARCHITECTURE.md)

---

## Common Tasks

### Using the Chatbot

```python
from src.core import Chatbot

chatbot = Chatbot(model_name="llama3.2", use_ollama=True, use_rag=True)
response = chatbot.chat("What is AI?")
```

See [API Reference - Core Chatbot](API_REFERENCE.md#core-chatbot-module)

### Adding RAG Knowledge

```python
from src.rag import RAGSystem

rag = RAGSystem()
rag.add_document("Knowledge text", metadata={"source": "Book"})
```

See [API Reference - RAG System](API_REFERENCE.md#rag-system-module)

### Generating Content

```python
from src.content import ContentGenerator

generator = ContentGenerator()
story = generator.generate_story("a magical adventure")
```

See [API Reference - Content Generator](API_REFERENCE.md#content-generator-module)

### Fine-tuning Models

```python
from src.training.fine_tune import fine_tune_model

fine_tune_model(model_name="gpt2", texts=training_texts, output_dir="./model")
```

See [API Reference - Training Module](API_REFERENCE.md#training-module)

---

## Project Structure

```
docs/
├── README.md              # This file
├── API_REFERENCE.md       # Complete API documentation
├── DEVELOPER_GUIDE.md     # Developer guide
├── ARCHITECTURE.md        # Architecture documentation
└── FUNCTION_INDEX.md      # Function quick reference
```

---

## Contributing

When adding new features:
1. Update relevant documentation
2. Add docstrings to new functions
3. Update the Function Index
4. Add examples to API Reference

---

## Support

- Check the [Developer Guide](DEVELOPER_GUIDE.md#troubleshooting) for common issues
- Review the [API Reference](API_REFERENCE.md) for function details
- See [Architecture](ARCHITECTURE.md) for system understanding

---

## Version

Documentation version: 1.0.0
Last updated: 2024

