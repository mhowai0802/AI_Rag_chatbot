"""
RAG (Retrieval-Augmented Generation) System
Provides document retrieval and context augmentation for the chatbot
Now uses ChromaDB as vector store (with fallback to file-based)
"""

import os
import json
import pickle
from typing import List, Dict, Tuple, Optional
import numpy as np
from pathlib import Path

# Try to import required libraries
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

try:
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class RAGSystem:
    """Retrieval-Augmented Generation system"""
    
    def __init__(self, embedding_model="text2vec3-small", knowledge_base_dir="knowledge_base", use_chroma=True, use_hyde=False, hyde_model="llama3.2"):
        self.embedding_model = embedding_model
        self.knowledge_base_dir = Path(knowledge_base_dir)
        self.knowledge_base_dir.mkdir(exist_ok=True)
        self.use_chroma = use_chroma and CHROMA_AVAILABLE
        self.use_hyde = use_hyde and OLLAMA_AVAILABLE
        self.hyde_model = hyde_model
        
        # Use ChromaDB if available, otherwise fallback to file-based
        if self.use_chroma:
            try:
                self.client = chromadb.PersistentClient(
                    path=str(self.knowledge_base_dir / "chroma_db"),
                    settings=Settings(anonymized_telemetry=False)
                )
                try:
                    self.collection = self.client.get_collection(name="rag_knowledge")
                    print("Using ChromaDB vector store (loaded existing collection)")
                except:
                    self.collection = self.client.create_collection(
                        name="rag_knowledge",
                        metadata={"description": "RAG knowledge base"}
                    )
                    print("Using ChromaDB vector store (created new collection)")
            except Exception as e:
                print(f"ChromaDB initialization failed: {e}, falling back to file-based storage")
                self.use_chroma = False
        
        if not self.use_chroma:
            # Fallback to file-based storage
            self.documents = []
            self.embeddings = []
            self.metadata = []
            self.vector_store_path = self.knowledge_base_dir / "vector_store.pkl"
            self.documents_path = self.knowledge_base_dir / "documents.json"
            self._load_knowledge_base()
            print("Using file-based vector store")
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for a text using Ollama"""
        if not OLLAMA_AVAILABLE:
            # Fallback: simple TF-IDF like embedding
            return self._simple_embedding(text)
        
        try:
            client = ollama.Client()
            response = client.embeddings(model=self.embedding_model, prompt=text)
            
            if isinstance(response, dict):
                return response.get('embedding', [])
            elif isinstance(response, tuple):
                return response[0].get('embedding', []) if response else []
            else:
                return self._simple_embedding(text)
        except Exception as e:
            print(f"Embedding error: {e}")
            return self._simple_embedding(text)
    
    def _simple_embedding(self, text: str) -> List[float]:
        """Simple fallback embedding (word frequency based)"""
        words = text.lower().split()
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # Create a simple 128-dimensional embedding
        embedding = [0.0] * 128
        for i, (word, freq) in enumerate(word_freq.items()):
            hash_val = hash(word) % 128
            embedding[hash_val] += freq / len(words)
        
        # Normalize
        norm = sum(x**2 for x in embedding) ** 0.5
        if norm > 0:
            embedding = [x / norm for x in embedding]
        
        return embedding
    
    def add_document(self, text: str, metadata: Dict = None):
        """Add a document to the knowledge base"""
        import time
        import uuid
        
        if metadata is None:
            metadata = {}
        
        # Validate input
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        # Truncate very long texts (some embedding models have limits)
        max_text_length = 8192  # Reasonable limit for most embedding models
        if len(text) > max_text_length:
            print(f"Warning: Text length ({len(text)}) exceeds limit ({max_text_length}), truncating...")
            text = text[:max_text_length]
        
        try:
            # Get embedding with error handling
            try:
                embedding = self._get_embedding(text)
                if not embedding or len(embedding) == 0:
                    raise ValueError("Failed to generate embedding: empty embedding returned")
            except Exception as e:
                error_msg = f"Failed to generate embedding: {e}"
                print(f"Error: {error_msg}")
                # If Ollama fails and we don't have fallback, raise the error
                if not OLLAMA_AVAILABLE:
                    raise RuntimeError(f"{error_msg}. Ollama is required for embeddings.")
                raise RuntimeError(error_msg)
            
            if self.use_chroma:
                # Use ChromaDB
                try:
                    # Generate unique document ID using timestamp and UUID to avoid collisions
                    # This is more reliable than counting existing documents
                    existing_ids = []
                    try:
                        existing_ids = self.collection.get()['ids']
                    except Exception as e:
                        print(f"Warning: Could not get existing IDs: {e}")
                    
                    # Use timestamp + UUID for uniqueness
                    doc_id = f"doc_{int(time.time() * 1000)}_{str(uuid.uuid4())[:8]}"
                    
                    # Ensure metadata values are serializable (ChromaDB requirement)
                    cleaned_metadata = {}
                    for key, value in metadata.items():
                        # ChromaDB requires metadata values to be str, int, float, or bool
                        if isinstance(value, (str, int, float, bool)):
                            cleaned_metadata[str(key)] = value
                        else:
                            cleaned_metadata[str(key)] = str(value)
                    
                    # Add to ChromaDB
                    self.collection.add(
                        embeddings=[embedding],
                        documents=[text],
                        metadatas=[cleaned_metadata],
                        ids=[doc_id]
                    )
                    print(f"Added document to ChromaDB: {doc_id}")
                except Exception as e:
                    error_msg = f"Failed to add document to ChromaDB: {e}"
                    print(f"Error: {error_msg}")
                    raise RuntimeError(error_msg)
            else:
                # Use file-based storage
                try:
                    # Ensure metadata is serializable
                    cleaned_metadata = {}
                    for key, value in metadata.items():
                        if isinstance(value, (str, int, float, bool, list, dict)):
                            cleaned_metadata[str(key)] = value
                        else:
                            cleaned_metadata[str(key)] = str(value)
                    
                    self.documents.append(text)
                    self.embeddings.append(embedding)
                    self.metadata.append(cleaned_metadata)
                    self._save_knowledge_base()
                    print(f"Added document to file-based storage (total: {len(self.documents)})")
                except Exception as e:
                    error_msg = f"Failed to save document to file-based storage: {e}"
                    print(f"Error: {error_msg}")
                    raise RuntimeError(error_msg)
        except Exception as e:
            # Re-raise with more context
            raise RuntimeError(f"Error adding document to RAG system: {e}")
    
    def add_documents_from_file(self, file_path: str):
        """Add documents from a JSON file"""
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    text = item.get('text', item.get('content', ''))
                    metadata = {k: v for k, v in item.items() if k not in ['text', 'content']}
                    if text:
                        self.add_document(text, metadata)
                else:
                    self.add_document(str(item))
        elif isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, str):
                    self.add_document(value, {'source': key})
                elif isinstance(value, list):
                    for item in value:
                        self.add_document(str(item), {'source': key})
    
    def _generate_hypothetical_document(self, query: str) -> str:
        """Generate a hypothetical document that answers the query (HyDE)."""
        if not OLLAMA_AVAILABLE or not self.use_hyde:
            return query
        
        try:
            client = ollama.Client()
            hyde_prompt = f"""Based on the following question, write a brief hypothetical answer or document that would answer it. 
Write it as if you are providing a factual, informative answer. Do not include the question itself, only the answer.

Question: {query}

Hypothetical Answer:"""
            
            response = client.generate(
                model=self.hyde_model,
                prompt=hyde_prompt,
                options={'temperature': 0.7, 'num_predict': 200}
            )
            
            if isinstance(response, dict):
                hyde_doc = response.get('response', '').strip()
            elif hasattr(response, 'response'):
                hyde_doc = response.response.strip()
            else:
                hyde_doc = str(response).strip()
            
            if hyde_doc:
                hyde_doc = hyde_doc.replace("Hypothetical Answer:", "").strip()
                hyde_doc = hyde_doc.split("\n\n")[0]
                return hyde_doc if hyde_doc else query
            return query
        except Exception as e:
            print(f"HyDE generation error: {e}, using original query")
            return query
    
    def retrieve(self, query: str, top_k: int = 3, use_hyde: Optional[bool] = None) -> List[Tuple[str, float, Dict]]:
        """Retrieve relevant documents for a query"""
        # Use HyDE if enabled
        if use_hyde is None:
            use_hyde = self.use_hyde
        
        if use_hyde:
            query = self._generate_hypothetical_document(query)
        
        if self.use_chroma:
            # Use ChromaDB for retrieval
            query_embedding = self._get_embedding(query)
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            
            retrieved = []
            if results['documents'] and len(results['documents'][0]) > 0:
                for i in range(len(results['documents'][0])):
                    doc_text = results['documents'][0][i]
                    distance = results['distances'][0][i] if 'distances' in results else 0.0
                    metadata = results['metadatas'][0][i] if 'metadatas' in results else {}
                    
                    # Convert distance to similarity score (Chroma uses distance, lower is better)
                    similarity = 1.0 / (1.0 + distance) if distance > 0 else 1.0
                    
                    if similarity > 0.1:  # Threshold for relevance
                        retrieved.append((doc_text, similarity, metadata))
            
            return retrieved
        else:
            # Use file-based retrieval
            if len(self.documents) == 0:
                return []
            
            query_embedding = self._get_embedding(query)
            
            if SKLEARN_AVAILABLE:
                # Use cosine similarity
                query_vec = np.array(query_embedding).reshape(1, -1)
                doc_matrix = np.array(self.embeddings)
                similarities = cosine_similarity(query_vec, doc_matrix)[0]
            else:
                # Manual cosine similarity
                similarities = []
                query_norm = sum(x**2 for x in query_embedding) ** 0.5
                for doc_emb in self.embeddings:
                    dot_product = sum(a * b for a, b in zip(query_embedding, doc_emb))
                    doc_norm = sum(x**2 for x in doc_emb) ** 0.5
                    if doc_norm > 0 and query_norm > 0:
                        similarity = dot_product / (query_norm * doc_norm)
                    else:
                        similarity = 0.0
                    similarities.append(similarity)
                similarities = np.array(similarities)
            
            # Get top-k results
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            results = []
            for idx in top_indices:
                if similarities[idx] > 0.1:  # Threshold for relevance
                    results.append((
                        self.documents[idx],
                        float(similarities[idx]),
                        self.metadata[idx]
                    ))
            
            return results
    
    def get_context(self, query: str, top_k: int = 3, use_hyde: Optional[bool] = None) -> str:
        """Get formatted context string from retrieved documents"""
        retrieved = self.retrieve(query, top_k, use_hyde=use_hyde)
        
        if not retrieved:
            return ""
        
        context_parts = []
        for i, (doc, score, metadata) in enumerate(retrieved, 1):
            source = metadata.get('source', 'Knowledge Base')
            context_parts.append(f"[Context {i} from {source} (relevance: {score:.2f})]\n{doc}")
        
        return "\n\n".join(context_parts)
    
    def _save_knowledge_base(self):
        """Save the knowledge base to disk"""
        try:
            # Save documents and metadata
            data = {
                'documents': self.documents,
                'metadata': self.metadata
            }
            with open(self.documents_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            # Save embeddings (as pickle for numpy arrays)
            with open(self.vector_store_path, 'wb') as f:
                pickle.dump(self.embeddings, f)
        except Exception as e:
            print(f"Error saving knowledge base: {e}")
    
    def _load_knowledge_base(self):
        """Load the knowledge base from disk"""
        try:
            if self.documents_path.exists():
                with open(self.documents_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.documents = data.get('documents', [])
                    self.metadata = data.get('metadata', [])
            
            if self.vector_store_path.exists():
                with open(self.vector_store_path, 'rb') as f:
                    self.embeddings = pickle.load(f)
            
            # Ensure lengths match
            min_len = min(len(self.documents), len(self.embeddings), len(self.metadata))
            self.documents = self.documents[:min_len]
            self.embeddings = self.embeddings[:min_len]
            self.metadata = self.metadata[:min_len]
            
            if len(self.documents) > 0:
                print(f"Loaded {len(self.documents)} documents from knowledge base")
        except Exception as e:
            print(f"Error loading knowledge base: {e}")
            self.documents = []
            self.embeddings = []
            self.metadata = []
    
    def delete_all(self):
        """Delete all documents from the knowledge base"""
        try:
            if self.use_chroma and hasattr(self, 'collection'):
                # Delete all documents from ChromaDB
                all_ids = self.collection.get()['ids']
                if all_ids:
                    self.collection.delete(ids=all_ids)
                    print(f"Deleted {len(all_ids)} documents from ChromaDB")
                    return len(all_ids)
                else:
                    print("No documents to delete")
                    return 0
            else:
                # Clear file-based storage
                doc_count = len(self.documents) if hasattr(self, 'documents') else 0
                self.documents = []
                self.embeddings = []
                self.metadata = []
                self._save_knowledge_base()
                print(f"Deleted {doc_count} documents from file-based storage")
                return doc_count
        except Exception as e:
            print(f"Error deleting all documents: {e}")
            raise RuntimeError(f"Failed to delete all documents: {e}")
    
    def get_collection_info(self) -> Dict:
        """Get information about the knowledge base"""
        try:
            if self.use_chroma and hasattr(self, 'collection'):
                try:
                    collection_data = self.collection.get()
                    return {
                        "total_documents": len(collection_data.get('ids', [])),
                        "vector_store": "ChromaDB",
                        "embedding_model": self.embedding_model,
                        "quantization": "none",
                        "hyde_enabled": self.use_hyde,
                        "hyde_model": self.hyde_model if self.use_hyde else None
                    }
                except Exception as e:
                    print(f"Error getting ChromaDB info: {e}")
                    # Fallback
                    return {
                        "total_documents": 0,
                        "vector_store": "ChromaDB (error)",
                        "embedding_model": self.embedding_model
                    }
            else:
                # File-based storage
                doc_count = len(self.documents) if hasattr(self, 'documents') else 0
                return {
                    "total_documents": doc_count,
                    "vector_store": "File-based",
                    "embedding_model": self.embedding_model,
                    "quantization": "none",
                    "hyde_enabled": self.use_hyde,
                    "hyde_model": self.hyde_model if self.use_hyde else None
                }
        except Exception as e:
            print(f"Error in get_collection_info: {e}")
            return {
                "total_documents": 0,
                "vector_store": "Unknown",
                "embedding_model": self.embedding_model
            }
    
    def initialize_default_knowledge(self):
        """Initialize with default knowledge about the chatbot system"""
        default_docs = [
            {
                "text": "This chatbot system uses Ollama for local LLM inference. Ollama allows running large language models locally without requiring cloud services. The system supports fine-tuning using LoRA (Low-Rank Adaptation) for efficient training.",
                "metadata": {"source": "System Architecture", "category": "Technology"}
            },
            {
                "text": "The fine-tuning process uses PyTorch and HuggingFace Transformers. LoRA enables efficient fine-tuning by only training a small subset of parameters. Quantization (4-bit) is used to reduce memory requirements during training.",
                "metadata": {"source": "Fine-tuning", "category": "Technology"}
            },
            {
                "text": "RAG (Retrieval-Augmented Generation) enhances the chatbot by retrieving relevant context from a knowledge base before generating responses. This allows the chatbot to provide more accurate and contextually relevant answers.",
                "metadata": {"source": "RAG System", "category": "Technology"}
            },
            {
                "text": "The content generator module can create stories, articles, poems, and other creative content. It uses NLP libraries like NLTK and spaCy for text processing and keyword extraction.",
                "metadata": {"source": "Content Generation", "category": "Features"}
            },
            {
                "text": "The system architecture includes: 1) Fine-tuning module for model training, 2) Inference engine for chat, 3) Content generator for creative content, 4) RAG system for knowledge retrieval, 5) Web interface built with Flask.",
                "metadata": {"source": "System Architecture", "category": "Architecture"}
            }
        ]
        
        if self.use_chroma:
            # Batch add to ChromaDB
            texts = [doc['text'] for doc in default_docs]
            metadatas = [doc['metadata'] for doc in default_docs]
            existing_count = len(self.collection.get()['ids'])
            ids = [f"default_{existing_count + i}" for i in range(len(texts))]
            
            embeddings = [self._get_embedding(text) for text in texts]
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            print("Initialized default knowledge base in ChromaDB")
        else:
            # Add to file-based storage
            for doc in default_docs:
                self.add_document(doc['text'], doc['metadata'])
            print("Initialized default knowledge base")


if __name__ == "__main__":
    # Test the RAG system
    rag = RAGSystem()
    rag.initialize_default_knowledge()
    
    # Test retrieval
    query = "How does fine-tuning work?"
    results = rag.retrieve(query, top_k=2)
    print(f"\nQuery: {query}")
    print(f"Retrieved {len(results)} documents:")
    for doc, score, meta in results:
        print(f"\nScore: {score:.3f}")
        print(f"Source: {meta.get('source', 'Unknown')}")
        print(f"Text: {doc[:200]}...")

