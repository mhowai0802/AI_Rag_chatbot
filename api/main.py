"""FastAPI backend application."""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import logging
from .models import get_model, reload_model
from .config import MODEL_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="NLP Chatbot & Content Generation API",
    description="API for chatbot interactions and content generation",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class ChatRequest(BaseModel):
    message: str
    context: Optional[str] = None


class ChatResponse(BaseModel):
    response: str


class GenerateRequest(BaseModel):
    prompt: str
    max_length: Optional[int] = 512
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 50
    num_return_sequences: Optional[int] = 1


class GenerateResponse(BaseModel):
    generated_text: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class DocumentRequest(BaseModel):
    text: str
    metadata: Optional[Dict] = None


class DocumentResponse(BaseModel):
    message: str
    total_documents: Optional[int] = None


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup."""
    try:
        logger.info("Loading model on startup...")
        model = get_model()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Error loading model on startup: {e}")


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "NLP Chatbot & Content Generation API",
        "docs": "/docs",
        "health": "/api/health"
    }


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    try:
        model = get_model()
        return HealthResponse(
            status="healthy",
            model_loaded=model is not None
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            model_loaded=False
        )


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Chatbot endpoint for conversational interactions.
    
    Args:
        request: Chat request with message and optional context
        
    Returns:
        Bot response
    """
    import traceback
    
    try:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        
        # Validate message length
        if len(request.message) > 10000:  # Reasonable limit
            raise HTTPException(
                status_code=400,
                detail=f"Message too long ({len(request.message)} chars). Maximum length is 10,000 characters."
            )
        
        model = get_model()
        
        # Check if model is available
        if model is None:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Please check server logs or try reloading the model."
            )
        
        # Check if chatbot is available
        if not hasattr(model, 'chatbot') or model.chatbot is None:
            raise HTTPException(
                status_code=503,
                detail="Chatbot instance not available. Model may not have initialized correctly."
            )
        
        # Try to generate response with detailed error handling
        try:
            logger.info(f"Processing chat request (message length: {len(request.message)} chars)")
            response = model.chat(
                message=request.message,
                context=request.context
            )
            
            # Validate response
            if response is None:
                raise ValueError("Chatbot returned None response")
            
            if not isinstance(response, str):
                response = str(response)
            
            logger.info(f"Chat response generated successfully (length: {len(response)} chars)")
            
        except Exception as chat_error:
            error_traceback = traceback.format_exc()
            logger.error(f"Error in chat generation: {chat_error}")
            logger.error(f"Traceback: {error_traceback}")
            
            # Provide more specific error messages
            error_msg = str(chat_error)
            if "ollama" in error_msg.lower() or "connection" in error_msg.lower():
                raise HTTPException(
                    status_code=503,
                    detail=f"Model service unavailable: {error_msg}. Make sure Ollama is running and the model is available."
                )
            elif "rag" in error_msg.lower() or "embedding" in error_msg.lower():
                raise HTTPException(
                    status_code=500,
                    detail=f"RAG system error: {error_msg}. Try disabling RAG or check RAG system status."
                )
            elif "timeout" in error_msg.lower():
                raise HTTPException(
                    status_code=504,
                    detail=f"Request timeout: {error_msg}. The model may be taking too long to respond."
                )
            else:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to generate response: {error_msg}"
                )
        
        return ChatResponse(response=response)
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        error_traceback = traceback.format_exc()
        logger.error(f"Unexpected error in chat endpoint: {e}")
        logger.error(f"Traceback: {error_traceback}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.post("/api/generate", response_model=GenerateResponse, tags=["Generation"])
async def generate_content(request: GenerateRequest):
    """
    Content generation endpoint.
    
    Args:
        request: Generation request with prompt and parameters
        
    Returns:
        Generated text
    """
    try:
        if not request.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")
        
        model = get_model()
        generated_text = model.generate_text(
            prompt=request.prompt,
            max_length=request.max_length,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            num_return_sequences=request.num_return_sequences
        )
        
        return GenerateResponse(generated_text=generated_text)
        
    except Exception as e:
        logger.error(f"Error in generate endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/reload-model", tags=["Model Management"])
async def reload_model_endpoint(model_path: Optional[str] = None):
    """
    Reload the model with optional new path.
    
    Args:
        model_path: Optional path to new model
        
    Returns:
        Success message
    """
    try:
        path = model_path or MODEL_PATH
        reload_model(model_path=path)
        return {"message": f"Model reloaded successfully from {path}"}
    except Exception as e:
        logger.error(f"Error reloading model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/rag/add-document", response_model=DocumentResponse, tags=["RAG"])
async def add_document(request: DocumentRequest):
    """
    Add a document to the RAG knowledge base.
    
    Args:
        request: Document request with text and optional metadata
        
    Returns:
        Success message with total document count
    """
    import traceback
    
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        # Validate text length (some embedding models have limits)
        text_length = len(request.text)
        if text_length > 100000:  # Reasonable limit
            raise HTTPException(
                status_code=400, 
                detail=f"Text too long ({text_length} chars). Maximum length is 100,000 characters."
            )
        
        model = get_model()
        
        # Access the chatbot's RAG system
        if not hasattr(model.chatbot, 'rag_system') or not model.chatbot.rag_system:
            raise HTTPException(
                status_code=500, 
                detail="RAG system not available. Make sure RAG is enabled when initializing the chatbot."
            )
        
        rag_system = model.chatbot.rag_system
        
        # Validate and prepare metadata
        metadata = request.metadata or {}
        # Ensure metadata values are serializable (ChromaDB requirement)
        cleaned_metadata = {}
        for key, value in metadata.items():
            # ChromaDB requires metadata values to be str, int, float, or bool
            if isinstance(value, (str, int, float, bool)):
                cleaned_metadata[str(key)] = value
            else:
                cleaned_metadata[str(key)] = str(value)
        
        # Try to add document with detailed error handling
        try:
            logger.info(f"Adding document (length: {text_length} chars) to RAG system")
            rag_system.add_document(request.text, cleaned_metadata)
            logger.info("Document added successfully")
        except Exception as add_error:
            error_traceback = traceback.format_exc()
            logger.error(f"Error in add_document call: {add_error}")
            logger.error(f"Traceback: {error_traceback}")
            
            # Provide more specific error messages
            error_msg = str(add_error)
            if "ollama" in error_msg.lower() or "connection" in error_msg.lower():
                raise HTTPException(
                    status_code=503,
                    detail=f"Embedding service unavailable: {error_msg}. Make sure Ollama is running and the embedding model is available."
                )
            elif "chroma" in error_msg.lower() or "collection" in error_msg.lower():
                raise HTTPException(
                    status_code=500,
                    detail=f"Vector store error: {error_msg}. Check ChromaDB configuration."
                )
            else:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to add document: {error_msg}"
                )
        
        # Get total document count
        try:
            if hasattr(rag_system, 'collection'):
                collection_data = rag_system.collection.get()
                total_docs = len(collection_data.get('ids', []))
            elif hasattr(rag_system, 'documents'):
                total_docs = len(rag_system.documents)
            elif hasattr(rag_system, 'get_collection_info'):
                info = rag_system.get_collection_info()
                total_docs = info.get('total_documents', 0)
            else:
                total_docs = None
        except Exception as count_error:
            logger.warning(f"Could not get document count: {count_error}")
            total_docs = None
        
        return DocumentResponse(
            message="Document added to knowledge base successfully",
            total_documents=total_docs
        )
            
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        error_traceback = traceback.format_exc()
        logger.error(f"Unexpected error adding document: {e}")
        logger.error(f"Traceback: {error_traceback}")
        raise HTTPException(
            status_code=500, 
            detail=f"Internal server error: {str(e)}"
        )


@app.delete("/api/rag/clear", tags=["RAG"])
async def clear_rag_system():
    """
    Clear all documents from the RAG knowledge base.
    
    Returns:
        Success message with number of documents deleted
    """
    import traceback
    
    try:
        model = get_model()
        
        # Access the chatbot's RAG system
        if not hasattr(model.chatbot, 'rag_system') or not model.chatbot.rag_system:
            raise HTTPException(
                status_code=404,
                detail="RAG system not available. Nothing to clear."
            )
        
        rag_system = model.chatbot.rag_system
        
        # Get current document count before deletion
        try:
            if hasattr(rag_system, 'get_collection_info'):
                info = rag_system.get_collection_info()
                doc_count_before = info.get('total_documents', 0)
            elif hasattr(rag_system, 'collection'):
                doc_count_before = len(rag_system.collection.get()['ids'])
            elif hasattr(rag_system, 'documents'):
                doc_count_before = len(rag_system.documents)
            else:
                doc_count_before = 0
        except Exception as e:
            logger.warning(f"Could not get document count before deletion: {e}")
            doc_count_before = 0
        
        # Delete all documents
        try:
            if hasattr(rag_system, 'delete_all'):
                deleted_count = rag_system.delete_all()
            elif hasattr(rag_system, 'delete_collection'):
                # For Qdrant, delete_collection removes everything
                rag_system.delete_collection()
                # Recreate collection
                rag_system._setup_collection()
                deleted_count = doc_count_before
            else:
                raise HTTPException(
                    status_code=500,
                    detail="RAG system does not support clearing documents"
                )
            
            logger.info(f"Cleared RAG system: deleted {deleted_count} documents")
            
            return {
                "message": f"Successfully cleared RAG knowledge base",
                "documents_deleted": deleted_count,
                "total_documents": 0
            }
            
        except Exception as delete_error:
            error_traceback = traceback.format_exc()
            logger.error(f"Error clearing RAG system: {delete_error}")
            logger.error(f"Traceback: {error_traceback}")
            
            error_msg = str(delete_error)
            if "chroma" in error_msg.lower() or "collection" in error_msg.lower():
                raise HTTPException(
                    status_code=500,
                    detail=f"Vector store error: {error_msg}. Check database configuration."
                )
            else:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to clear RAG system: {error_msg}"
                )
                
    except HTTPException:
        raise
    except Exception as e:
        error_traceback = traceback.format_exc()
        logger.error(f"Unexpected error clearing RAG system: {e}")
        logger.error(f"Traceback: {error_traceback}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.get("/api/rag/status", tags=["RAG"])
async def rag_status():
    """
    Get RAG system status.
    
    Returns:
        RAG system status and document count
    """
    try:
        model = get_model()
        if hasattr(model.chatbot, 'rag_system') and model.chatbot.rag_system:
            rag_system = model.chatbot.rag_system
            
            # Get collection info if available
            if hasattr(rag_system, 'get_collection_info'):
                info = rag_system.get_collection_info()
                return {
                    "rag_enabled": True,
                    "total_documents": info.get("total_documents", 0),
                    "status": "active",
                    "vector_store": info.get("vector_store", "Unknown"),
                    "embedding_model": info.get("embedding_model", "Unknown"),
                    "quantization": info.get("quantization", "none"),
                    "hyde_enabled": info.get("hyde_enabled", False),
                    "hyde_model": info.get("hyde_model")
                }
            else:
                # Fallback for older RAG systems
                if hasattr(rag_system, 'collection'):
                    total_docs = len(rag_system.collection.get()['ids'])
                    vector_store = "ChromaDB"
                elif hasattr(rag_system, 'documents'):
                    total_docs = len(rag_system.documents)
                    vector_store = "File-based"
                else:
                    total_docs = 0
                    vector_store = "Unknown"
                
                return {
                    "rag_enabled": True,
                    "total_documents": total_docs,
                    "status": "active",
                    "vector_store": vector_store,
                    "embedding_model": getattr(rag_system, 'embedding_model', 'Unknown'),
                    "quantization": "none",
                    "hyde_enabled": getattr(rag_system, 'use_hyde', False),
                    "hyde_model": getattr(rag_system, 'hyde_model', None)
                }
        else:
            return {
                "rag_enabled": False,
                "total_documents": 0,
                "status": "not_available"
            }
    except Exception as e:
        logger.error(f"Error getting RAG status: {e}")
        return {
            "rag_enabled": False,
            "total_documents": 0,
            "status": "error",
            "error": str(e)
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

