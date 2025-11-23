"""
Main Chatbot Class for Inference

This module provides the core Chatbot class that handles:
- Model loading (Ollama or HuggingFace)
- Conversation management
- RAG integration
- Response generation
"""

import os
import json
import torch
import re
from typing import Optional, List, Dict, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Try to import ollama, but make it optional
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

# Try to import RAG system (use ChromaDB)
# Qdrant import kept for compatibility but not used
try:
    from ..rag.rag_system_qdrant import RAGSystemQdrant
    RAG_QDRANT_AVAILABLE = False  # Disabled - using ChromaDB instead
except ImportError:
    RAG_QDRANT_AVAILABLE = False

try:
    from ..rag.rag_system import RAGSystem
    RAG_CHROMA_AVAILABLE = True
except ImportError:
    RAG_CHROMA_AVAILABLE = False

RAG_AVAILABLE = RAG_QDRANT_AVAILABLE or RAG_CHROMA_AVAILABLE

# Try to import content generator
try:
    from ..content.content_generator import ContentGenerator
    CONTENT_GENERATOR_AVAILABLE = True
except ImportError:
    CONTENT_GENERATOR_AVAILABLE = False


class Chatbot:
    """
    Main chatbot class for inference with RAG support.
    
    This class provides a unified interface for:
    - Loading and managing language models (Ollama or HuggingFace)
    - Handling conversations with history management
    - Integrating RAG (Retrieval-Augmented Generation) for context-aware responses
    - Detecting user intent for specialized responses
    - Generating formatted, context-aware responses
    
    Attributes:
        model_name (str): Name of the model to use
        fine_tuned_path (Optional[str]): Path to fine-tuned model weights
        use_ollama (bool): Whether to use Ollama for inference
        use_rag (bool): Whether to enable RAG system
        tokenizer: Model tokenizer (if using HuggingFace)
        model: Language model (if using HuggingFace)
        content_generator: ContentGenerator instance for specialized content
        conversation_history (List[Dict]): List of conversation exchanges
        rag_system (Optional[RAGSystem]): RAG system instance if enabled
    
    Example:
        >>> chatbot = Chatbot(model_name="llama3.2", use_ollama=True, use_rag=True)
        >>> response = chatbot.chat("What is artificial intelligence?")
        >>> print(response)
    """
    
    def __init__(
        self, 
        model_name: str = "llama2", 
        fine_tuned_path: Optional[str] = None, 
        use_ollama: bool = True, 
        use_rag: bool = True
    ):
        """
        Initialize the Chatbot.
        
        Args:
            model_name: Name of the model to use (e.g., "llama2", "llama3.2")
            fine_tuned_path: Optional path to fine-tuned model weights
            use_ollama: Whether to use Ollama for inference (default: True)
            use_rag: Whether to enable RAG system (default: True)
        """
        self.model_name = model_name
        self.fine_tuned_path = fine_tuned_path
        self.use_ollama = use_ollama
        self.use_rag = use_rag and RAG_AVAILABLE
        self.tokenizer = None
        self.model = None
        
        # Initialize content generator if available
        if CONTENT_GENERATOR_AVAILABLE:
            self.content_generator = ContentGenerator(model_name=model_name)
        else:
            self.content_generator = None
        
        self.conversation_history: List[Dict[str, str]] = []
        self.past_key_values = None  # KV cache for conversation acceleration
        self.use_kv_cache = True
        
        # Initialize RAG system if available (use ChromaDB with text2vec3-small)
        if self.use_rag:
            try:
                # Use ChromaDB (primary)
                if RAG_CHROMA_AVAILABLE:
                    self.rag_system = RAGSystem(
                        embedding_model="text2vec3-small",
                        use_chroma=True,
                        use_hyde=False,  # HyDE disabled
                        hyde_model=self.model_name
                    )
                    info = self.rag_system.get_collection_info()
                    if info.get("total_documents", 0) == 0:
                        self.rag_system.initialize_default_knowledge()
                        info = self.rag_system.get_collection_info()
                    hyde_status = "with HyDE" if info.get("hyde_enabled", False) else ""
                    print(f"RAG system initialized: ChromaDB with text2vec3-small, {info.get('total_documents', 0)} documents {hyde_status}")
                else:
                    raise ImportError("ChromaDB not available")
            except Exception as e:
                print(f"Warning: Could not initialize RAG system: {e}")
                import traceback
                traceback.print_exc()
                self.use_rag = False
                self.rag_system = None
        else:
            self.rag_system = None
        
        self._load_model()
    
    def _load_model(self) -> None:
        """
        Load the model and tokenizer.
        
        Tries to load from Ollama first if use_ollama=True, otherwise falls back
        to HuggingFace models. Handles model pulling and error cases gracefully.
        """
        if self.use_ollama and OLLAMA_AVAILABLE:
            try:
                client = ollama.Client()
                models_response = client.list()
                
                # Handle different response formats
                if isinstance(models_response, dict):
                    model_list = models_response.get('models', [])
                elif isinstance(models_response, tuple):
                    model_list = models_response[0].get('models', []) if models_response else []
                else:
                    model_list = models_response if hasattr(models_response, '__iter__') else []
                
                # Check if model exists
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
                return
            except Exception as e:
                print(f"Ollama not available: {e}. Falling back to HuggingFace...")
                self.use_ollama = False
        
        if not self.use_ollama:
            # Load from HuggingFace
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
            except Exception as e:
                print(f"Error loading HuggingFace model: {e}")
                print("Please use Ollama models or ensure HuggingFace model path is correct.")
                raise
            
            # Load fine-tuned LoRA weights if available
            if self.fine_tuned_path and os.path.exists(self.fine_tuned_path):
                try:
                    self.model = PeftModel.from_pretrained(self.model, self.fine_tuned_path)
                    print("Loaded fine-tuned weights")
                except Exception as e:
                    print(f"Could not load fine-tuned weights: {e}")
    
    def _generate_with_ollama(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7, use_cache: bool = True) -> Optional[str]:
        """
        Generate response using Ollama model.
        Note: Ollama handles KV cache internally for optimal performance.
        
        Args:
            prompt: Input prompt for generation
            max_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            use_cache: Whether to use KV cache (Ollama handles this internally)
            
        Returns:
            Generated response text or None if error
        """
        """
        Generate response using Ollama.
        
        Args:
            prompt: Input prompt for generation
            max_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (0.0-1.0)
            
        Returns:
            Generated response text or None if error
        """
        try:
            if hasattr(ollama, 'Client'):
                client = ollama.Client()
                try:
                    messages = [
                        {'role': 'system', 'content': self._get_system_prompt()},
                        {'role': 'user', 'content': prompt.split('## Conversation:')[-1].strip() if '## Conversation:' in prompt else prompt}
                    ]
                    response = client.chat(
                        model=self.model_name,
                        messages=messages,
                        options={
                            'temperature': temperature,
                            'num_predict': max_tokens
                        }
                    )
                    return response.get('message', {}).get('content', '')
                except:
                    response = client.generate(
                        model=self.model_name,
                        prompt=prompt,
                        options={
                            'temperature': temperature,
                            'num_predict': max_tokens
                        }
                    )
                    return response.get('response', '')
            elif hasattr(ollama, 'chat'):
                messages = [
                    {'role': 'system', 'content': self._get_system_prompt()},
                    {'role': 'user', 'content': prompt.split('## Conversation:')[-1].strip() if '## Conversation:' in prompt else prompt}
                ]
                response = ollama.chat(
                    model=self.model_name,
                    messages=messages,
                    options={
                        'temperature': temperature,
                        'num_predict': max_tokens
                    }
                )
                return response.get('message', {}).get('content', '')
            elif hasattr(ollama, 'generate'):
                response = ollama.generate(
                    model=self.model_name,
                    prompt=prompt,
                    options={
                        'temperature': temperature,
                        'num_predict': max_tokens
                    }
                )
                return response.get('response', '')
            else:
                return None
        except Exception as e:
            print(f"Error generating with Ollama: {e}")
            return None
    
    def _generate_with_huggingface(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7, use_cache: bool = True) -> str:
        """
        Generate response using HuggingFace model with KV cache support.
        
        Args:
            prompt: Input prompt for generation
            max_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            use_cache: Whether to use KV cache
            
        Returns:
            Generated response text
        """
        if self.model is None or self.tokenizer is None:
            return "Model not loaded properly."
        
        # Use KV cache if enabled and we have cached values
        if use_cache and self.use_kv_cache and self.past_key_values is not None:
            # Use incremental generation with KV cache
            return self._generate_with_kv_cache_incremental(prompt, max_tokens, temperature)
        
        # Standard generation without KV cache (first turn or cache disabled)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        generation_kwargs = {
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "do_sample": True,
            "top_p": 0.9,
            "top_k": 50,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": use_cache and self.use_kv_cache,
        }
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **generation_kwargs,
                return_dict_in_generate=True,
                output_attentions=False,
                output_hidden_states=False
            )
        
        # Extract generated tokens
        generated_ids = outputs.sequences[0]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        response = response[len(prompt):].strip()
        
        # Store past_key_values for next turn if available
        if use_cache and self.use_kv_cache and hasattr(outputs, 'past_key_values'):
            # Note: model.generate() doesn't directly return past_key_values
            # We'll need to use model.forward() for proper KV cache
            # For now, we'll enable it on next call by using incremental generation
            pass
        
        return response
    
    def _generate_with_kv_cache_incremental(self, new_input: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
        """
        Generate with KV cache using incremental forward passes.
        Only processes new tokens, reusing cached key-value pairs.
        
        Args:
            new_input: New input text (only the new part, not full conversation)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Generated response text
        """
        if self.model is None or self.tokenizer is None:
            return "Model not loaded properly."
        
        # Tokenize only the new input
        new_inputs = self.tokenizer(new_input, return_tensors="pt", add_special_tokens=False)
        new_inputs = {k: v.to(self.model.device) for k, v in new_inputs.items()}
        
        generated_tokens = []
        input_ids = new_inputs['input_ids']
        
        # Process new input tokens with KV cache
        with torch.no_grad():
            # Forward pass for new input tokens
            model_inputs = {
                **new_inputs,
                "past_key_values": self.past_key_values,
                "use_cache": True
            }
            
            outputs = self.model(**model_inputs)
            self.past_key_values = outputs.past_key_values
            
            # Get logits for next token prediction
            logits = outputs.logits[:, -1:, :]
            
            # Generate tokens incrementally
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
                
                # Prepare for next iteration with cached KV
                model_inputs = {
                    "input_ids": next_token.unsqueeze(0),
                    "past_key_values": self.past_key_values,
                    "use_cache": True
                }
                
                # Forward pass for next token
                outputs = self.model(**model_inputs)
                self.past_key_values = outputs.past_key_values
                logits = outputs.logits
        
        # Decode generated tokens
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return response.strip()
    
    def _get_system_prompt(self) -> str:
        """
        Get system prompt with formatting instructions.
        
        Returns:
            System prompt string with formatting guidelines
        """
        return """You are a helpful AI assistant. Please follow these guidelines when responding:

1. **Format your responses clearly**:
   - Use markdown formatting (headers, bold, italic, lists)
   - Use bullet points (•) or numbered lists for multiple items
   - Use line breaks to separate paragraphs
   - Use code blocks (```) for code examples

2. **Structure your answers**:
   - Start with a brief summary if the answer is long
   - Organize information logically
   - Use headers (##) for main sections
   - Use sub-bullets for detailed points

3. **Be concise but complete**:
   - Provide clear, direct answers
   - Include relevant examples when helpful
   - Cite sources when using context from knowledge base

4. **Use proper formatting**:
   - **Bold** for important terms
   - *Italic* for emphasis
   - `Code` for technical terms or code
   - Lists for multiple points

5. **When using context**:
   - Clearly indicate when information comes from the knowledge base
   - Synthesize information rather than copying verbatim
   - Provide comprehensive answers based on available context

Remember: Well-formatted responses are easier to read and understand."""

    def _format_conversation(self, user_input: str, context: Optional[str] = None) -> str:
        """
        Format conversation prompt with improved structure.
        
        Args:
            user_input: User's input message
            context: Optional RAG context to include
            
        Returns:
            Formatted prompt string
        """
        system_prompt = self._get_system_prompt()
        
        if context:
            prompt = f"""{system_prompt}

## Context from Knowledge Base:
{context}

## Conversation:
"""
        else:
            prompt = f"""{system_prompt}

## Conversation:
"""
        
        # Add conversation history if available
        if self.conversation_history:
            history_lines = []
            for h in self.conversation_history[-3:]:  # Last 3 exchanges
                history_lines.append(f"User: {h['user']}")
                history_lines.append(f"Assistant: {h['assistant']}")
                history_lines.append("")
            
            prompt += "\n".join(history_lines)
            prompt += f"\nUser: {user_input}\nAssistant:"
        else:
            prompt += f"User: {user_input}\nAssistant:"
        
        return prompt
    
    def _detect_intent(self, user_input: str) -> str:
        """
        Detect user intent for specialized responses.
        
        Args:
            user_input: User's input message
            
        Returns:
            Intent type: 'story', 'generate', 'question', or 'general'
        """
        user_lower = user_input.lower()
        
        if any(word in user_lower for word in ['story', 'tale', 'narrative', 'tell me about']):
            return 'story'
        
        if any(word in user_lower for word in ['generate', 'create', 'write', 'compose']):
            return 'generate'
        
        if '?' in user_input or any(word in user_lower for word in ['what', 'how', 'why', 'when', 'where', 'explain']):
            return 'question'
        
        return 'general'
    
    def chat(
        self, 
        user_input: str, 
        max_tokens: int = 512, 
        temperature: float = 0.7, 
        use_rag_context: bool = True
    ) -> str:
        """
        Main chat function with RAG support.
        
        This is the primary method for interacting with the chatbot. It handles:
        - Intent detection for specialized responses
        - RAG context retrieval
        - Response generation
        - Response cleaning and formatting
        - Conversation history management
        
        Args:
            user_input: User's message
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0-1.0)
            use_rag_context: Whether to use RAG context
            
        Returns:
            Assistant's response text
        """
        intent = self._detect_intent(user_input)
        
        # Handle specialized intents
        if intent == 'story' and self.content_generator:
            response = self.content_generator.generate_story(user_input)
        elif intent == 'generate' and self.content_generator:
            response = self.content_generator.generate_content(user_input)
        else:
            # Regular conversation with optional RAG
            rag_context = ""
            if self.use_rag and use_rag_context and self.rag_system:
                rag_context = self.rag_system.get_context(user_input, top_k=3)
            
            # Format prompt with RAG context if available
            if rag_context:
                formatted_context = rag_context.replace("[Context", "### Context").replace("]\n", "]\n\n")
                prompt = self._format_conversation(user_input, context=formatted_context)
            else:
                prompt = self._format_conversation(user_input)
            
            if self.use_ollama:
                response = self._generate_with_ollama(prompt, max_tokens, temperature, use_cache=self.use_kv_cache)
            else:
                response = self._generate_with_huggingface(prompt, max_tokens, temperature, use_cache=self.use_kv_cache)
            
            # Clean up and format response
            if response:
                response = re.sub(r'User:.*?Assistant:', '', response, flags=re.DOTALL)
                response = re.sub(r'Relevant Context:.*?User:', '', response, flags=re.DOTALL)
                response = re.sub(r'## Context from Knowledge Base:.*?## Conversation:', '', response, flags=re.DOTALL)
                response = re.sub(r'## Conversation:.*?User:', '', response, flags=re.DOTALL)
                
                if "User:" in response:
                    response = response.split("User:")[0].strip()
                if "user:" in response:
                    response = response.split("user:")[0].strip()
                
                response = re.sub(r'\n\n\n+', '\n\n', response)
                response = response.strip()
        
        # Update conversation history
        self.conversation_history.append({
            'user': user_input,
            'assistant': response
        })
        
        # Keep history manageable
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
            # Reset KV cache when history is truncated to avoid inconsistencies
            if self.use_kv_cache:
                self.past_key_values = None
        
        return response
    
    def reset_conversation(self) -> None:
        """Reset conversation history and KV cache."""
        self.conversation_history = []
        self.past_key_values = None
        print("Conversation history and KV cache reset")
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """
        Get conversation history.
        
        Returns:
            List of conversation exchanges, each with 'user' and 'assistant' keys
        """
        return self.conversation_history

