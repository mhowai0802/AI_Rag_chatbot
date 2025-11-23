"""
Inference script for chatbot with engaging conversation capabilities
Uses fine-tuned model for generating responses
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
    print("Warning: ollama package not available. Install with: pip install ollama")

# Try to import RAG system
try:
    from rag_system import RAGSystem
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("Warning: RAG system not available")


class Chatbot:
    """Main chatbot class for inference"""
    
    def __init__(self, model_name="llama2", fine_tuned_path=None, use_ollama=True, use_rag=True):
        self.model_name = model_name
        self.fine_tuned_path = fine_tuned_path
        self.use_ollama = use_ollama
        self.use_rag = use_rag and RAG_AVAILABLE
        self.tokenizer = None
        self.model = None
        self.content_generator = ContentGenerator()
        self.conversation_history = []
        self.past_key_values = None  # KV cache for conversation acceleration
        self.use_kv_cache = True  # Enable KV cache by default
        
        # Initialize RAG system if available
        if self.use_rag:
            try:
                self.rag_system = RAGSystem(use_chroma=True)  # Use ChromaDB by default
                # Initialize with default knowledge if empty
                if hasattr(self.rag_system, 'get_collection_info'):
                    info = self.rag_system.get_collection_info()
                    if info["total_documents"] == 0:
                        self.rag_system.initialize_default_knowledge()
                        info = self.rag_system.get_collection_info()  # Refresh info
                    print(f"RAG system initialized: {info['vector_store']} with {info['total_documents']} documents")
                else:
                    # Fallback for older RAG system versions
                    if hasattr(self.rag_system, 'documents'):
                        doc_count = len(self.rag_system.documents)
                    elif hasattr(self.rag_system, 'collection'):
                        doc_count = len(self.rag_system.collection.get()['ids'])
                    else:
                        doc_count = 0
                    
                    if doc_count == 0:
                        self.rag_system.initialize_default_knowledge()
                    print(f"RAG system initialized with {doc_count} documents")
            except Exception as e:
                print(f"Warning: Could not initialize RAG system: {e}")
                import traceback
                traceback.print_exc()
                self.use_rag = False
                self.rag_system = None
        else:
            self.rag_system = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the model and tokenizer"""
        if self.use_ollama and OLLAMA_AVAILABLE:
            try:
                # Check if model exists in Ollama - try different API patterns
                client = ollama.Client()
                models_response = client.list()
                
                # Handle different response formats
                if isinstance(models_response, dict):
                    model_list = models_response.get('models', [])
                elif isinstance(models_response, tuple):
                    # Sometimes returns (models_dict,)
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
        elif self.use_ollama and not OLLAMA_AVAILABLE:
            print("Ollama package not installed. Falling back to HuggingFace...")
            self.use_ollama = False
        
        if not self.use_ollama:
            # Load from HuggingFace - use a valid model name
            if self.fine_tuned_path and os.path.exists(self.fine_tuned_path):
                model_path = self.fine_tuned_path
            else:
                # Use a valid HuggingFace model (not Ollama model names)
                model_path = "meta-llama/Llama-2-7b-chat-hf"  # Fallback to a valid HF model
            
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
    
    def _generate_with_ollama(self, prompt, max_tokens=512, temperature=0.7):
        """Generate response using Ollama"""
        try:
            # Try chat API first (better for formatted responses)
            if hasattr(ollama, 'Client'):
                client = ollama.Client()
                try:
                    # Use chat API with system message for better formatting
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
                    # Fallback to generate API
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
                # Direct chat function call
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
                # Direct generate function call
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
    
    def _generate_with_huggingface(self, prompt, max_tokens=512, temperature=0.7, use_cache=True):
        """Generate response using HuggingFace model with KV cache support"""
        if self.model is None or self.tokenizer is None:
            return "Model not loaded properly."
        
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        # Prepare generation kwargs with KV cache
        generation_kwargs = {
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "do_sample": True,
            "top_p": 0.9,
            "top_k": 50,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        
        # Add KV cache if enabled and available
        if use_cache and self.use_kv_cache and self.past_key_values is not None:
            generation_kwargs["past_key_values"] = self.past_key_values
            generation_kwargs["use_cache"] = True
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **generation_kwargs
            )
            
            # Extract past_key_values from outputs if available
            # Note: model.generate() returns past_key_values in the outputs when use_cache=True
            # We need to handle this properly for next iteration
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the generated part
        response = response[len(prompt):].strip()
        
        # Note: For proper KV cache management, we would need to use model.forward() 
        # instead of model.generate() to get past_key_values. For now, we'll reset
        # cache on each new conversation turn to avoid complexity.
        # In production, you'd want to properly manage past_key_values across turns.
        
        return response
    
    def _get_system_prompt(self):
        """Get system prompt with formatting instructions"""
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

    def _format_conversation(self, user_input, context=None):
        """Format conversation prompt with improved structure"""
        system_prompt = self._get_system_prompt()
        
        if context:
            # Format with RAG context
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
                history_lines.append("")  # Empty line between exchanges
            
            prompt += "\n".join(history_lines)
            prompt += f"\nUser: {user_input}\nAssistant:"
        else:
            prompt += f"User: {user_input}\nAssistant:"
        
        return prompt
    
    def _detect_intent(self, user_input):
        """Detect user intent for specialized responses"""
        user_lower = user_input.lower()
        
        # Story/narrative request
        if any(word in user_lower for word in ['story', 'tale', 'narrative', 'tell me about']):
            return 'story'
        
        # Content generation request
        if any(word in user_lower for word in ['generate', 'create', 'write', 'compose']):
            return 'generate'
        
        # Question
        if '?' in user_input or any(word in user_lower for word in ['what', 'how', 'why', 'when', 'where', 'explain']):
            return 'question'
        
        return 'general'
    
    def chat(self, user_input, max_tokens=512, temperature=0.7, use_rag_context=True):
        """Main chat function with RAG support"""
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
                # Retrieve relevant context from knowledge base
                rag_context = self.rag_system.get_context(user_input, top_k=3)
            
            # Format prompt with RAG context if available
            if rag_context:
                # Format RAG context more clearly
                formatted_context = rag_context.replace("[Context", "### Context").replace("]\n", "]\n\n")
                prompt = self._format_conversation(user_input, context=formatted_context)
            else:
                prompt = self._format_conversation(user_input)
            
            if self.use_ollama:
                response = self._generate_with_ollama(prompt, max_tokens, temperature)
            else:
                response = self._generate_with_huggingface(prompt, max_tokens, temperature)
            
            # Clean up and format response
            if response:
                # Remove any repeated prompts or conversation markers
                response = re.sub(r'User:.*?Assistant:', '', response, flags=re.DOTALL)
                response = re.sub(r'Relevant Context:.*?User:', '', response, flags=re.DOTALL)
                response = re.sub(r'## Context from Knowledge Base:.*?## Conversation:', '', response, flags=re.DOTALL)
                response = re.sub(r'## Conversation:.*?User:', '', response, flags=re.DOTALL)
                
                # Remove any trailing conversation markers
                if "User:" in response:
                    response = response.split("User:")[0].strip()
                if "user:" in response:
                    response = response.split("user:")[0].strip()
                
                # Clean up formatting
                response = re.sub(r'\n\n\n+', '\n\n', response)  # Remove triple+ newlines
                response = response.strip()
                
                # Ensure proper markdown formatting
                # Fix common markdown issues
                response = re.sub(r'\*\*([^*]+)\*\*', r'**\1**', response)  # Ensure bold formatting
                response = re.sub(r'`([^`]+)`', r'`\1`', response)  # Ensure code formatting
        
        # Update conversation history
        self.conversation_history.append({
            'user': user_input,
            'assistant': response
        })
        
        # Keep history manageable
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
        
        return response
    
    def reset_conversation(self):
        """Reset conversation history and KV cache"""
        self.conversation_history = []
        self.past_key_values = None  # Clear KV cache
    
    def get_conversation_history(self):
        """Get conversation history"""
        return self.conversation_history


def main():
    """Interactive chatbot interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run chatbot inference")
    parser.add_argument("--model", type=str, default="llama2", help="Model name")
    parser.add_argument("--fine-tuned", type=str, default=None, help="Path to fine-tuned model")
    parser.add_argument("--no-ollama", action="store_true", help="Disable Ollama")
    
    args = parser.parse_args()
    
    print("Initializing chatbot...")
    chatbot = Chatbot(
        model_name=args.model,
        fine_tuned_path=args.fine_tuned,
        use_ollama=not args.no_ollama
    )
    
    print("\n" + "="*50)
    print("Chatbot Ready! Type 'quit' or 'exit' to end the conversation.")
    print("Type 'reset' to clear conversation history.")
    print("="*50 + "\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if user_input.lower() == 'reset':
                chatbot.reset_conversation()
                print("Conversation history cleared.\n")
                continue
            
            print("Assistant: ", end="", flush=True)
            response = chatbot.chat(user_input)
            print(response + "\n")
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()

