"""
Fine-tuning script for chatbot using Ollama and PyTorch
Supports LoRA (Low-Rank Adaptation) for efficient fine-tuning
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from tqdm import tqdm

# Try to import ollama, but make it optional
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("Warning: ollama package not available. Install with: pip install ollama")


class ChatDataset(Dataset):
    """Dataset class for conversational data"""
    
    def __init__(self, conversations, tokenizer, max_length=512):
        self.conversations = conversations
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.conversations)
    
    def __getitem__(self, idx):
        conversation = self.conversations[idx]
        
        # Format conversation as: "User: {input}\nAssistant: {output}"
        if isinstance(conversation, dict):
            text = f"User: {conversation.get('input', conversation.get('user', ''))}\nAssistant: {conversation.get('output', conversation.get('assistant', ''))}"
        else:
            text = str(conversation)
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': encoding['input_ids'].flatten()
        }


def load_training_data(data_path):
    """Load training data from JSON file"""
    if os.path.exists(data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    else:
        # Return sample data if file doesn't exist
        return [
            {
                "input": "Hello, how are you?",
                "output": "Hello! I'm doing great, thank you for asking. How can I assist you today?"
            },
            {
                "input": "Tell me a story",
                "output": "Once upon a time, in a land far away, there was a curious explorer who discovered a magical library filled with stories from every corner of the world."
            },
            {
                "input": "What is artificial intelligence?",
                "output": "Artificial intelligence is a branch of computer science that aims to create systems capable of performing tasks that typically require human intelligence, such as learning, reasoning, and problem-solving."
            }
        ]


def setup_model_and_tokenizer(model_name="llama2", use_quantization=True):
    """Setup model and tokenizer with optional quantization"""
    
    # Check if Ollama model is available, otherwise use HuggingFace model
    if OLLAMA_AVAILABLE:
        try:
            # Try to use Ollama's model
            client = ollama.Client()
            models = client.list()
            model_available = any(m['name'] == model_name for m in models.get('models', []))
            
            if not model_available:
                print(f"Model {model_name} not found in Ollama. Pulling...")
                client.pull(model_name)
        except Exception as e:
            print(f"Ollama not available or error: {e}")
            print("Using HuggingFace model instead...")
            model_name = "meta-llama/Llama-2-7b-chat-hf"  # Fallback
    else:
        print("Ollama not available. Using HuggingFace model...")
        model_name = "meta-llama/Llama-2-7b-chat-hf"  # Fallback
    
    # Use GPT-2 for fine-tuning if Ollama model specified (since Ollama models aren't directly fine-tunable)
    if 'llama' in model_name.lower() or 'ollama' in model_name.lower():
        hf_model_name = "gpt2"  # Use GPT-2 as base model for fine-tuning
        print(f"Note: Using GPT-2 for fine-tuning (Ollama models use different format)")
    else:
        hf_model_name = model_name
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        hf_model_name,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Configure quantization for memory efficiency
    if use_quantization:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = None
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        hf_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16
    )
    
    # Prepare model for k-bit training
    if use_quantization:
        model = prepare_model_for_kbit_training(model)
    
    return model, tokenizer


def setup_lora(model, r=16, lora_alpha=32, target_modules=None):
    """Setup LoRA configuration for efficient fine-tuning"""
    
    if target_modules is None:
        # Default target modules for LLaMA models
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


def fine_tune(
    model_name="llama2",
    data_path="training_data.json",
    output_dir="./fine_tuned_model",
    num_epochs=3,
    batch_size=4,
    learning_rate=2e-4,
    use_lora=True,
    use_quantization=True
):
    """Main fine-tuning function"""
    
    print("Loading model and tokenizer...")
    model, tokenizer = setup_model_and_tokenizer(model_name, use_quantization)
    
    if use_lora:
        print("Setting up LoRA...")
        model = setup_lora(model)
    
    print("Loading training data...")
    conversations = load_training_data(data_path)
    
    print(f"Creating dataset with {len(conversations)} conversations...")
    dataset = ChatDataset(conversations, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        warmup_steps=100,
        learning_rate=learning_rate,
        fp16=True,
        logging_steps=10,
        save_steps=500,
        evaluation_strategy="no",
        save_total_limit=3,
        load_best_model_at_end=False,
        report_to="none"
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=lambda x: {
            'input_ids': torch.stack([item['input_ids'] for item in x]),
            'attention_mask': torch.stack([item['attention_mask'] for item in x]),
            'labels': torch.stack([item['labels'] for item in x])
        }
    )
    
    print("Starting fine-tuning...")
    trainer.train()
    
    print(f"Saving fine-tuned model to {output_dir}...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    print("Fine-tuning completed!")
    return model, tokenizer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tune a chatbot model")
    parser.add_argument("--model", type=str, default="llama2", help="Model name")
    parser.add_argument("--data", type=str, default="training_data.json", help="Path to training data")
    parser.add_argument("--output", type=str, default="./fine_tuned_model", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--no-lora", action="store_true", help="Disable LoRA")
    parser.add_argument("--no-quantization", action="store_true", help="Disable quantization")
    
    args = parser.parse_args()
    
    fine_tune(
        model_name=args.model,
        data_path=args.data,
        output_dir=args.output,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_lora=not args.no_lora,
        use_quantization=not args.no_quantization
    )

