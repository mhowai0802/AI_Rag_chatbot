"""Model management for FastAPI backend."""
import logging
from typing import Optional
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.chatbot import Chatbot
from config.config import MODEL_PATH, MODEL_NAME, DEVICE

logger = logging.getLogger(__name__)

# Global model instance
_model_instance: Optional[Chatbot] = None


class ModelWrapper:
    """Wrapper class to provide API-compatible interface."""
    
    def __init__(self, chatbot: Chatbot):
        self.chatbot = chatbot
    
    def chat(self, message: str, context: Optional[str] = None) -> str:
        """
        Chat interface compatible with API.
        
        Args:
            message: User message
            context: Optional context (prepended to message)
            
        Returns:
            Response text
        """
        if not self.chatbot:
            raise RuntimeError("Chatbot instance is not available")
        
        # If context provided, prepend it to the message
        if context:
            full_message = f"{context}\n\nUser: {message}"
        else:
            full_message = message
        
        try:
            response = self.chatbot.chat(full_message)
            if response is None:
                raise ValueError("Chatbot returned None response")
            return response
        except Exception as e:
            logger.error(f"Error in chatbot.chat(): {e}")
            raise
    
    def generate_text(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        num_return_sequences: int = 1
    ) -> str:
        """
        Generate text from prompt.
        
        Args:
            prompt: Input prompt
            max_length: Maximum length
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling
            num_return_sequences: Number of sequences (ignored, returns first)
            
        Returns:
            Generated text
        """
        # Use chat method for generation
        return self.chatbot.chat(
            prompt,
            max_tokens=max_length,
            temperature=temperature
        )


def get_model() -> ModelWrapper:
    """
    Get or create the model instance.
    
    Returns:
        ModelWrapper instance
    """
    global _model_instance
    
    if _model_instance is None:
        logger.info(f"Loading model: {MODEL_NAME} from {MODEL_PATH}")
        try:
            # Try to use Ollama first (recommended)
            chatbot = Chatbot(
                model_name=MODEL_NAME if MODEL_NAME != "gpt2" else "llama3.2",
                use_ollama=True,
                use_rag=True
            )
            _model_instance = ModelWrapper(chatbot)
            logger.info("Model loaded successfully with Ollama")
        except Exception as e:
            logger.warning(f"Failed to load with Ollama: {e}, trying HuggingFace...")
            try:
                # Fallback to HuggingFace
                chatbot = Chatbot(
                    model_name=MODEL_NAME,
                    fine_tuned_path=str(MODEL_PATH) if Path(MODEL_PATH).exists() else None,
                    use_ollama=False,
                    use_rag=False
                )
                _model_instance = ModelWrapper(chatbot)
                logger.info("Model loaded successfully with HuggingFace")
            except Exception as e2:
                logger.error(f"Failed to load model: {e2}")
                raise
    
    return _model_instance


def reload_model(model_path: Optional[str] = None) -> None:
    """
    Reload the model with optional new path.
    
    Args:
        model_path: Optional path to new model
    """
    global _model_instance
    
    logger.info(f"Reloading model from: {model_path or MODEL_PATH}")
    _model_instance = None
    
    if model_path:
        # Update MODEL_PATH if provided
        import config.config as config_module
        config_module.MODEL_PATH = model_path
    
    # Force reload
    get_model()
    logger.info("Model reloaded successfully")

