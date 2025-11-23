"""
Optimized inference with proper KV cache management
This version properly maintains KV cache across conversation turns for acceleration
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from content_generator import ContentGenerator
import re

# Try to import ollama, but make it optional
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

# Try to import RAG system
try:
    from rag_system import RAGSystem
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False


class OptimizedChatbot:
    """
    Chatbot with KV cache acceleration for multi-turn conversations
    KV cache stores computed key-value pairs from previous tokens,
    avoiding recomputation and significantly speeding up generation.
    """
    
    def __init__(self, model_name="llama2", fine_tuned_path=None, use_ollama=True, use_rag=True):
        self.model_name = model_name
        self.fine_tuned_path = fine_tuned_path
        self.use_ollama = use_ollama
        self.use_rag = use_rag and RAG_AVAILABLE
        self.tokenizer = None
        self.model = None
        self.content_generator = ContentGenerator()
        self.conversation_history = []
        
        # KV cache for acceleration
        self.past_key_values = None
        self.cached_prompt_length = 0
        self.use_kv_cache = True
        
        # Initialize RAG system if available
        if self.use_rag:
            try:
                self.rag_system = RAGSystem()
                if len(self.rag_system.documents) == 0:
                    self.rag_system.initialize_default_knowledge()
            except Exception as e:
                print(f"Warning: Could not initialize RAG system: {e}")
                self.use_rag = False
                self.rag_system = None
        else:
            self.rag_system = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the model and tokenizer"""
        if self.use_ollama and OLLAMA_AVAILABLE:
            try:
                client = ollama.Client()
                models_response = client.list()
                
                if isinstance(models_response, dict):
                    model_list = models_response.get('models', [])
                elif isinstance(models_response, tuple):
                    model_list = models_response[0].get('models', []) if models_response else []
                else:
                    model_list = models_response if hasattr(models_response, '__iter__') else []
                
                model_available = False
                for m in model_list:
                    model_name_check = m.model if hasattr(m, 'model') else (m.get('name') if isinstance(m, dict) else str(m))
                    if model_name_check == self.model_name or model_name_check.startswith(self.model_name):
                        model_available = True
                        break
                
                if not model_available:
                    print(f"Model {self.model_name} not found. Pulling from Ollama...")
                    client.pull(self.model_name)
                
                print(f"Using Ollama model: {self.model_name}")
                print("Note: Ollama handles KV cache internally for optimal performance")
                return
            except Exception as e:
                print(f"Ollama not available: {e}. Falling back to HuggingFace...")
                self.use_ollama = False
        
        if not self.use_ollama:
            if self.fine_tuned_path and os.path.exists(self.fine_tuned_path):
                model_path = self.fine_tuned_path
            else:
                model_path = "meta-llama/Llama-2-7b-chat-hf"
            
            print(f"Loading model from: {model_path}")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    trust_remote_code=True
                )
                
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    trust_remote_code=True
                )
                
                # Enable KV cache in model config
                if hasattr(self.model.config, 'use_cache'):
                    self.model.config.use_cache = True
                
                if self.fine_tuned_path and os.path.exists(self.fine_tuned_path):
                    try:
                        self.model = PeftModel.from_pretrained(self.model, self.fine_tuned_path)
                        print("Loaded fine-tuned weights")
                    except Exception as e:
                        print(f"Could not load fine-tuned weights: {e}")
                
                print("KV cache enabled for HuggingFace model")
            except Exception as e:
                print(f"Error loading HuggingFace model: {e}")
                raise
    
    def _generate_with_kv_cache(self, new_input_text, max_tokens=512, temperature=0.7):
        """
        Generate with KV cache - only processes new tokens
        This is significantly faster for multi-turn conversations
        """
        if self.model is None or self.tokenizer is None:
            return "Model not loaded properly."
        
        # Tokenize only the new input (not the entire conversation)
        new_inputs = self.tokenizer(new_input_text, return_tensors="pt", add_special_tokens=False)
        new_inputs = {k: v.to(self.model.device) for k, v in new_inputs.items()}
        
        # Prepare model inputs
        model_inputs = {
            **new_inputs,
            "use_cache": True,
        }
        
        if self.past_key_values is not None:
            model_inputs["past_key_values"] = self.past_key_values
        
        # Forward pass
        with torch.no_grad():
            outputs = self.model(**model_inputs)
            
            # Update past_key_values for next turn
            self.past_key_values = outputs.past_key_values
            
            # Get logits for next token prediction
            logits = outputs.logits[:, -1:, :]  # Only last token logits
            
            # Generate tokens one by one using the logits
            generated_tokens = []
            input_ids = new_inputs['input_ids']
            
            for _ in range(max_tokens):
                # Sample next token
                if temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    next_token = torch.multinomial(probs.squeeze(1), num_samples=1)
                else:
                    next_token = torch.argmax(logits, dim=-1)
                
                # Check for EOS token
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
                
                generated_tokens.append(next_token.item())
                
                # Prepare for next iteration
                model_inputs = {
                    "input_ids": next_token,
                    "past_key_values": self.past_key_values,
                    "use_cache": True
                }
                
                # Forward pass for next token
                outputs = self.model(**model_inputs)
                self.past_key_values = outputs.past_key_values
                logits = outputs.logits
                
                # Update cached prompt length
                self.cached_prompt_length += 1
        
        # Decode generated tokens
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return response.strip()
    
    def _generate_with_huggingface(self, prompt, max_tokens=512, temperature=0.7):
        """Generate response using HuggingFace model"""
        if self.use_kv_cache and self.past_key_values is not None:
            # Use optimized KV cache generation
            return self._generate_with_kv_cache(prompt, max_tokens, temperature)
        
        # Standard generation (first turn or cache disabled)
        if self.model is None or self.tokenizer is None:
            return "Model not loaded properly."
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response[len(prompt):].strip()
        
        # Store initial prompt length for KV cache
        self.cached_prompt_length = len(prompt.split())
        
        return response
    
    def _generate_with_ollama(self, prompt, max_tokens=512, temperature=0.7):
        """Generate response using Ollama (KV cache handled internally)"""
        try:
            if hasattr(ollama, 'Client'):
                client = ollama.Client()
                response = client.generate(
                    model=self.model_name,
                    prompt=prompt,
                    options={
                        'temperature': temperature,
                        'num_predict': max_tokens
                    }
                )
            elif hasattr(ollama, 'generate'):
                response = ollama.generate(
                    model=self.model_name,
                    prompt=prompt,
                    options={
                        'temperature': temperature,
                        'num_predict': max_tokens
                    }
                )
            else:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[{'role': 'user', 'content': prompt}],
                    options={
                        'temperature': temperature,
                        'num_predict': max_tokens
                    }
                )
                return response.get('message', {}).get('content', '')
            
            return response.get('response', '')
        except Exception as e:
            print(f"Error generating with Ollama: {e}")
            return None
    
    def _format_conversation(self, user_input, context=None):
        """Format conversation prompt"""
        if context:
            prompt = f"{context}\n\nUser: {user_input}\nAssistant:"
        else:
            if self.conversation_history:
                history = "\n".join([
                    f"User: {h['user']}\nAssistant: {h['assistant']}"
                    for h in self.conversation_history[-3:]
                ])
                prompt = f"{history}\nUser: {user_input}\nAssistant:"
            else:
                prompt = f"User: {user_input}\nAssistant:"
        
        return prompt
    
    def _detect_intent(self, user_input):
        """Detect user intent for specialized responses"""
        user_lower = user_input.lower()
        
        if any(word in user_lower for word in ['story', 'tale', 'narrative', 'tell me about']):
            return 'story'
        
        if any(word in user_lower for word in ['generate', 'create', 'write', 'compose']):
            return 'generate'
        
        if '?' in user_input or any(word in user_lower for word in ['what', 'how', 'why', 'when', 'where', 'explain']):
            return 'question'
        
        return 'general'
    
    def chat(self, user_input, max_tokens=512, temperature=0.7, use_rag_context=True):
        """Main chat function with RAG and KV cache support"""
        intent = self._detect_intent(user_input)
        
        # Handle specialized intents
        if intent == 'story':
            response = self.content_generator.generate_story(user_input)
        elif intent == 'generate':
            response = self.content_generator.generate_content(user_input)
        else:
            # Regular conversation with optional RAG
            rag_context = ""
            if self.use_rag and use_rag_context and self.rag_system:
                rag_context = self.rag_system.get_context(user_input, top_k=3)
            
            # Format prompt
            if rag_context:
                prompt = self._format_conversation(user_input, context=f"Relevant Context:\n{rag_context}")
            else:
                prompt = self._format_conversation(user_input)
            
            if self.use_ollama:
                response = self._generate_with_ollama(prompt, max_tokens, temperature)
            else:
                response = self._generate_with_huggingface(prompt, max_tokens, temperature)
            
            # Clean up response
            if response:
                response = re.sub(r'User:.*?Assistant:', '', response, flags=re.DOTALL)
                response = re.sub(r'Relevant Context:.*?User:', '', response, flags=re.DOTALL)
                response = response.strip()
        
        # Update conversation history
        self.conversation_history.append({
            'user': user_input,
            'assistant': response
        })
        
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
            # Reset KV cache when history is truncated
            self.past_key_values = None
        
        return response
    
    def reset_conversation(self):
        """Reset conversation history and KV cache"""
        self.conversation_history = []
        self.past_key_values = None
        self.cached_prompt_length = 0
    
    def get_conversation_history(self):
        """Get conversation history"""
        return self.conversation_history
    
    def enable_kv_cache(self):
        """Enable KV cache acceleration"""
        self.use_kv_cache = True
    
    def disable_kv_cache(self):
        """Disable KV cache acceleration"""
        self.use_kv_cache = False
        self.past_key_values = None

