"""Data preprocessing utilities for fine-tuning."""
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
from datasets import Dataset
from transformers import GPT2Tokenizer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_json_data(file_path: str) -> List[Dict]:
    """Load data from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def load_csv_data(file_path: str, text_column: str = "text") -> List[str]:
    """Load text data from CSV file."""
    df = pd.read_csv(file_path)
    return df[text_column].tolist()


def prepare_chatbot_data(data: List[Dict], user_key: str = "user", bot_key: str = "bot") -> List[str]:
    """
    Prepare chatbot data in conversation format.
    
    Args:
        data: List of dictionaries with user and bot messages
        user_key: Key for user messages
        bot_key: Key for bot messages
        
    Returns:
        List of formatted conversation strings
    """
    formatted_data = []
    for item in data:
        if user_key in item and bot_key in item:
            formatted = f"User: {item[user_key]}\nBot: {item[bot_key]}"
            formatted_data.append(formatted)
    return formatted_data


def prepare_text_data(data: List[str]) -> List[str]:
    """
    Prepare plain text data for language modeling.
    
    Args:
        data: List of text strings
        
    Returns:
        List of formatted text strings
    """
    return data


def tokenize_dataset(texts: List[str], tokenizer: GPT2Tokenizer, max_length: int = 512) -> Dataset:
    """
    Tokenize texts for training.
    
    Args:
        texts: List of text strings
        tokenizer: Tokenizer instance
        max_length: Maximum sequence length
        
    Returns:
        Tokenized dataset
    """
    def tokenize_function(examples):
        # Tokenize texts
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
        
        # Labels are same as input_ids for language modeling
        tokenized["labels"] = tokenized["input_ids"].clone()
        
        return tokenized
    
    # Create dataset
    dataset = Dataset.from_dict({"text": texts})
    
    # Tokenize
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )
    
    return tokenized_dataset


def create_sample_dataset(output_path: str = "data/sample_train.json"):
    """
    Create a sample training dataset.
    
    Args:
        output_path: Path to save sample dataset
    """
    sample_data = [
        {
            "user": "Hello, how are you?",
            "bot": "Hello! I'm doing well, thank you for asking. How can I help you today?"
        },
        {
            "user": "What is artificial intelligence?",
            "bot": "Artificial intelligence (AI) is the simulation of human intelligence by machines, particularly computer systems. It involves learning, reasoning, and self-correction."
        },
        {
            "user": "Tell me a joke",
            "bot": "Why don't scientists trust atoms? Because they make up everything!"
        },
        {
            "user": "What's the weather like?",
            "bot": "I don't have access to real-time weather data. You might want to check a weather service or app for current conditions."
        },
        {
            "user": "Explain machine learning",
            "bot": "Machine learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed. It uses algorithms to analyze data, identify patterns, and make predictions."
        }
    ]
    
    # Create directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save sample data
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Sample dataset created at {output_path}")
    return sample_data

