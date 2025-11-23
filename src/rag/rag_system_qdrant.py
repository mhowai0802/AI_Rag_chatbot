"""
RAG (Retrieval-Augmented Generation) System with Qdrant
Uses text2vec3-small embeddings and binary quantization (Qdrant 1.10+)
"""

import os
import json
import uuid
from typing import List, Dict, Tuple, Optional
from pathlib import Path

# Try to import required libraries
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, VectorParams, PointStruct, 
        CollectionStatus, OptimizersConfigDiff,
        BinaryQuantization, BinaryQuantizationConfig,
        ScalarQuantization, ScalarQuantizationConfig
    )
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

try:
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class RAGSystemQdrant:
    """Retrieval-Augmented Generation system using Qdrant with binary quantization"""
    
    def __init__(
        self, 
        embedding_model: str = "text2vec3-small",
        knowledge_base_dir: str = "knowledge_base",
        collection_name: str = "rag_knowledge",
        use_binary_quantization: bool = True,
        use_hyde: bool = False,
        hyde_model: str = "llama3.2",
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None
    ):
        """
        Initialize RAG system with Qdrant.
        
        Args:
            embedding_model: Embedding model name (default: text2vec3-small)
            knowledge_base_dir: Directory for knowledge base storage
            collection_name: Qdrant collection name
            use_binary_quantization: Enable binary quantization (Qdrant 1.10+)
            use_hyde: Enable Hypothetical Document Embeddings (HyDE)
            hyde_model: LLM model for generating hypothetical documents
            qdrant_url: Qdrant server URL (None for local)
            qdrant_api_key: Qdrant API key (if using cloud)
        """
        self.embedding_model = embedding_model
        self.knowledge_base_dir = Path(knowledge_base_dir)
        self.knowledge_base_dir.mkdir(exist_ok=True)
        self.collection_name = collection_name
        self.use_binary_quantization = use_binary_quantization
        self.use_hyde = use_hyde and OLLAMA_AVAILABLE
        self.hyde_model = hyde_model
        
        if not QDRANT_AVAILABLE:
            raise ImportError(
                "Qdrant client not available. Install with: pip install qdrant-client>=1.10.0"
            )
        
        # Initialize Qdrant client
        if qdrant_url:
            self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        else:
            # Local Qdrant instance
            qdrant_path = str(self.knowledge_base_dir / "qdrant_db")
            self.client = QdrantClient(path=qdrant_path)
        
        # Create or get collection
        self._setup_collection()
        
        print(f"RAG System initialized with Qdrant (embedding: {embedding_model})")
        if use_binary_quantization:
            print("Binary quantization enabled (Qdrant 1.10+)")
        if self.use_hyde:
            print(f"HyDE (Hypothetical Document Embeddings) enabled (model: {hyde_model})")
    
    def _setup_collection(self):
        """Setup Qdrant collection with binary quantization"""
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_exists = any(c.name == self.collection_name for c in collections)
            
            if collection_exists:
                self.collection = self.client.get_collection(self.collection_name)
                print(f"Loaded existing Qdrant collection: {self.collection_name}")
            else:
                # Create new collection with binary quantization
                vector_config = VectorParams(
                    size=384,  # text2vec3-small produces 384-dimensional vectors
                    distance=Distance.COSINE
                )
                
                # Configure quantization
                quantization_config = None
                if self.use_binary_quantization:
                    quantization_config = BinaryQuantization(
                        binary=BinaryQuantizationConfig(
                            always_ram=True  # Keep quantized vectors in RAM
                        )
                    )
                    print("Binary quantization configured")
                
                # Create collection
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=vector_config,
                    quantization_config=quantization_config,
                    optimizers_config=OptimizersConfigDiff(
                        indexing_threshold=10000  # Index after 10k points
                    )
                )
                print(f"Created new Qdrant collection: {self.collection_name}")
                
        except Exception as e:
            print(f"Error setting up Qdrant collection: {e}")
            raise
    
    def _get_embedding(self, text: str) -> List[float]:
        """
        Get embedding for text using text2vec3-small via Ollama.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector (384 dimensions for text2vec3-small)
        """
        if not OLLAMA_AVAILABLE:
            return self._simple_embedding(text)
        
        try:
            client = ollama.Client()
            # Use text2vec3-small model
            response = client.embeddings(model=self.embedding_model, prompt=text)
            
            if isinstance(response, dict):
                embedding = response.get('embedding', [])
            elif isinstance(response, tuple):
                embedding = response[0].get('embedding', []) if response else []
            else:
                embedding = []
            
            if embedding:
                return embedding
            else:
                return self._simple_embedding(text)
                
        except Exception as e:
            print(f"Embedding error with {self.embedding_model}: {e}")
            # Try fallback models if text2vec3-small fails
            fallback_models = ["bge-small", "nomic-embed-text"]
            for fallback_model in fallback_models:
                try:
                    client = ollama.Client()
                    response = client.embeddings(model=fallback_model, prompt=text)
                    if isinstance(response, dict):
                        embedding = response.get('embedding', [])
                        if embedding:
                            print(f"Using fallback model: {fallback_model}")
                            return embedding
                except:
                    continue
            return self._simple_embedding(text)
    
    def _simple_embedding(self, text: str) -> List[float]:
        """Simple fallback embedding (384 dimensions to match text2vec3-small)"""
        words = text.lower().split()
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # Create 384-dimensional embedding
        embedding = [0.0] * 384
        for word, freq in word_freq.items():
            hash_val = hash(word) % 384
            embedding[hash_val] += freq / len(words) if words else 0
        
        # Normalize
        norm = sum(x**2 for x in embedding) ** 0.5
        if norm > 0:
            embedding = [x / norm for x in embedding]
        
        return embedding
    
    def add_document(self, text: str, metadata: Dict = None, doc_id: Optional[str] = None):
        """
        Add a document to the knowledge base.
        
        Args:
            text: Document text
            metadata: Optional metadata dictionary
            doc_id: Optional document ID (auto-generated if None)
        """
        if metadata is None:
            metadata = {}
        
        # Get embedding
        embedding = self._get_embedding(text)
        
        # Generate ID if not provided (Qdrant requires UUID or integer)
        if doc_id is None:
            collection_info = self.client.get_collection(self.collection_name)
            doc_id = str(uuid.uuid4())  # Generate UUID for Qdrant
        
        # Create point
        point = PointStruct(
            id=doc_id,
            vector=embedding,
            payload={
                "text": text,
                **metadata
            }
        )
        
        # Upsert point
        self.client.upsert(
            collection_name=self.collection_name,
            points=[point]
        )
        
        print(f"Added document to Qdrant: {doc_id}")
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None, ids: List[str] = None):
        """
        Add multiple documents to the knowledge base.
        
        Args:
            texts: List of document texts
            metadatas: List of metadata dictionaries (optional)
            ids: List of document IDs (optional)
        """
        if metadatas is None:
            metadatas = [{}] * len(texts)
        
        if ids is None:
            # Generate UUIDs for Qdrant (requires UUID format)
            ids = [str(uuid.uuid4()) for _ in range(len(texts))]
        
        # Get embeddings
        embeddings = [self._get_embedding(text) for text in texts]
        
        # Create points
        points = [
            PointStruct(
                id=doc_id,
                vector=embedding,
                payload={
                    "text": text,
                    **metadata
                }
            )
            for doc_id, embedding, text, metadata in zip(ids, embeddings, texts, metadatas)
        ]
        
        # Batch upsert
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        
        print(f"Added {len(texts)} documents to Qdrant")
    
    def _generate_hypothetical_document(self, query: str) -> str:
        """
        Generate a hypothetical document that answers the query (HyDE).
        
        Args:
            query: User query
            
        Returns:
            Hypothetical document text
        """
        if not OLLAMA_AVAILABLE:
            return query  # Fallback to original query
        
        try:
            client = ollama.Client()
            
            # Prompt for generating hypothetical answer
            hyde_prompt = f"""Based on the following question, write a brief hypothetical answer or document that would answer it. 
Write it as if you are providing a factual, informative answer. Do not include the question itself, only the answer.

Question: {query}

Hypothetical Answer:"""
            
            # Generate hypothetical document
            response = client.generate(
                model=self.hyde_model,
                prompt=hyde_prompt,
                options={
                    'temperature': 0.7,
                    'num_predict': 200  # Short hypothetical answer
                }
            )
            
            if isinstance(response, dict):
                hyde_doc = response.get('response', '').strip()
            elif hasattr(response, 'response'):
                hyde_doc = response.response.strip()
            else:
                hyde_doc = str(response).strip()
            
            # Clean up the response
            if hyde_doc:
                # Remove prompt artifacts
                hyde_doc = hyde_doc.replace("Hypothetical Answer:", "").strip()
                hyde_doc = hyde_doc.split("\n\n")[0]  # Take first paragraph
                return hyde_doc if hyde_doc else query
            
            return query
            
        except Exception as e:
            print(f"HyDE generation error: {e}, using original query")
            return query
    
    def retrieve(self, query: str, top_k: int = 3, use_hyde: Optional[bool] = None) -> List[Tuple[str, float, Dict]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query text
            top_k: Number of documents to retrieve
            use_hyde: Override HyDE setting (None uses instance setting)
            
        Returns:
            List of tuples (text, score, metadata)
        """
        # Use HyDE if enabled
        if use_hyde is None:
            use_hyde = self.use_hyde
        
        if use_hyde:
            # Generate hypothetical document and embed it
            hyde_doc = self._generate_hypothetical_document(query)
            query_embedding = self._get_embedding(hyde_doc)
        else:
            # Use original query embedding
            query_embedding = self._get_embedding(query)
        
        # Search in Qdrant - handle different API versions
        try:
            # Try query_points method (Qdrant 1.7+)
            if hasattr(self.client, 'query_points'):
                search_response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_embedding,
                    limit=top_k,
                    with_payload=True,
                    with_vectors=False
                )
                # Extract points from QueryResponse
                if hasattr(search_response, 'points'):
                    search_results = search_response.points
                elif hasattr(search_response, 'result'):
                    search_results = search_response.result
                else:
                    search_results = search_response
            # Try query method (alternative API)
            elif hasattr(self.client, 'query'):
                search_response = self.client.query(
                    collection_name=self.collection_name,
                    query=query_embedding,
                    limit=top_k,
                    with_payload=True,
                    with_vectors=False
                )
                if hasattr(search_response, 'points'):
                    search_results = search_response.points
                else:
                    search_results = search_response
            # Try search method (older API)
            elif hasattr(self.client, 'search'):
                search_results = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=query_embedding,
                    limit=top_k,
                    with_payload=True,
                    with_vectors=False
                )
            else:
                # List available methods for debugging
                available_methods = [m for m in dir(self.client) if not m.startswith('_') and ('query' in m.lower() or 'search' in m.lower() or 'scroll' in m.lower())]
                raise AttributeError(
                    f"Qdrant client has no search/query method. Available methods: {available_methods}. "
                    "Please check qdrant-client version: pip install --upgrade qdrant-client>=1.7.0"
                )
        except Exception as e:
            error_msg = f"Qdrant search error: {e}. Please ensure qdrant-client is installed: pip install --upgrade qdrant-client>=1.7.0"
            print(error_msg)
            raise RuntimeError(error_msg)
        
        # Format results (handle both API versions)
        results = []
        for result in search_results:
            # Handle different result structures
            if hasattr(result, 'payload'):
                payload = result.payload
                score = getattr(result, 'score', 1.0)
            elif isinstance(result, dict):
                payload = result.get('payload', {})
                score = result.get('score', 1.0)
            else:
                # Try to access as object attributes
                payload = getattr(result, 'payload', {})
                score = getattr(result, 'score', 1.0)
            
            text = payload.get("text", "") if isinstance(payload, dict) else getattr(payload, 'text', '')
            metadata = {k: v for k, v in (payload.items() if isinstance(payload, dict) else payload.__dict__.items()) if k != "text"}
            results.append((text, score, metadata))
        
        return results
    
    def get_context(self, query: str, top_k: int = 3, use_hyde: Optional[bool] = None) -> str:
        """
        Get formatted context from retrieved documents.
        
        Args:
            query: Query text
            top_k: Number of documents to retrieve
            use_hyde: Override HyDE setting (None uses instance setting)
            
        Returns:
            Formatted context string
        """
        results = self.retrieve(query, top_k, use_hyde=use_hyde)
        
        if not results:
            return ""
        
        context_parts = []
        for i, (text, score, metadata) in enumerate(results, 1):
            source = metadata.get("source", metadata.get("filename", "Unknown"))
            context_parts.append(f"[Context {i} (score: {score:.3f}, source: {source})]\n{text}")
        
        return "\n\n".join(context_parts)
    
    def get_collection_info(self) -> Dict:
        """Get collection information."""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "vector_store": "Qdrant",
                "total_documents": info.points_count,
                "collection_name": self.collection_name,
                "embedding_model": self.embedding_model,
                "quantization": "binary" if self.use_binary_quantization else "none",
                "hyde_enabled": self.use_hyde,
                "hyde_model": self.hyde_model if self.use_hyde else None
            }
        except Exception as e:
            return {
                "vector_store": "Qdrant",
                "total_documents": 0,
                "error": str(e)
            }
    
    def delete_all(self):
        """Delete all documents from the collection"""
        try:
            # Get all document IDs
            collection_info = self.client.get_collection(self.collection_name)
            total_points = collection_info.points_count
            
            if total_points > 0:
                # Delete all points by scrolling through and deleting in batches
                # First, get all point IDs
                from qdrant_client.models import Filter
                
                # Scroll to get all IDs (handle pagination)
                all_point_ids = []
                offset = None
                
                while True:
                    scroll_result = self.client.scroll(
                        collection_name=self.collection_name,
                        limit=1000,  # Process in batches of 1000
                        offset=offset,
                        with_payload=False,
                        with_vectors=False
                    )
                    
                    points, next_offset = scroll_result
                    
                    if points:
                        all_point_ids.extend([point.id for point in points])
                    
                    if next_offset is None:
                        break
                    offset = next_offset
                
                if all_point_ids:
                    # Delete all points
                    self.client.delete(
                        collection_name=self.collection_name,
                        points_selector=all_point_ids
                    )
                    print(f"Deleted {len(all_point_ids)} documents from Qdrant")
                    return len(all_point_ids)
                else:
                    print("No documents to delete")
                    return 0
            else:
                print("Collection is already empty")
                return 0
        except Exception as e:
            print(f"Error deleting all documents: {e}")
            # Fallback: delete and recreate collection
            try:
                self.delete_collection()
                self._setup_collection()
                print(f"Deleted collection and recreated (had {total_points} documents)")
                return total_points
            except Exception as e2:
                raise RuntimeError(f"Failed to delete all documents: {e}. Fallback also failed: {e2}")
    
    def delete_collection(self):
        """Delete the entire collection (use with caution)."""
        self.client.delete_collection(self.collection_name)
        print(f"Deleted collection: {self.collection_name}")
    
    def initialize_default_knowledge(self):
        """Initialize with default knowledge about the chatbot system."""
        default_docs = [
            {
                "text": "This is a finance knowledge chatbot that can answer questions about finance, economics, markets, and investments.",
                "metadata": {"source": "system", "category": "introduction"}
            },
            {
                "text": "The chatbot uses RAG (Retrieval-Augmented Generation) to provide accurate answers based on uploaded documents and knowledge base.",
                "metadata": {"source": "system", "category": "rag"}
            }
        ]
        
        texts = [doc["text"] for doc in default_docs]
        metadatas = [doc["metadata"] for doc in default_docs]
        
        self.add_documents(texts, metadatas)
        print("Initialized default knowledge base in Qdrant")

