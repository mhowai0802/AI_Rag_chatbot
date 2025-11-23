"""
RAG (Retrieval-Augmented Generation) System with Chroma Vector Store
Provides document retrieval and context augmentation using ChromaDB
"""

import os
from typing import List, Dict, Tuple, Optional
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
    print("Warning: chromadb not available. Install with: pip install chromadb")


class RAGSystemChroma:
    """Retrieval-Augmented Generation system using ChromaDB vector store"""
    
    def __init__(self, embedding_model="nomic-embed-text", knowledge_base_dir="knowledge_base", collection_name="rag_knowledge"):
        self.embedding_model = embedding_model
        self.knowledge_base_dir = Path(knowledge_base_dir)
        self.knowledge_base_dir.mkdir(exist_ok=True)
        self.collection_name = collection_name
        
        # Initialize ChromaDB
        if not CHROMA_AVAILABLE:
            raise ImportError("ChromaDB is required. Install with: pip install chromadb")
        
        # Create ChromaDB client (persistent storage)
        self.client = chromadb.PersistentClient(
            path=str(self.knowledge_base_dir / "chroma_db"),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"Loaded existing Chroma collection: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "RAG knowledge base"}
            )
            print(f"Created new Chroma collection: {collection_name}")
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for a text using Ollama"""
        if not OLLAMA_AVAILABLE:
            raise RuntimeError("Ollama is required for embeddings. Install with: pip install ollama")
        
        try:
            client = ollama.Client()
            response = client.embeddings(model=self.embedding_model, prompt=text)
            
            if isinstance(response, dict):
                return response.get('embedding', [])
            elif isinstance(response, tuple):
                return response[0].get('embedding', []) if response else []
            else:
                raise ValueError("Unexpected response format from Ollama")
        except Exception as e:
            print(f"Embedding error: {e}")
            raise
    
    def add_document(self, text: str, metadata: Dict = None, doc_id: Optional[str] = None):
        """
        Add a document to the Chroma vector store
        
        Args:
            text: Document text to add
            metadata: Optional metadata dictionary
            doc_id: Optional document ID (auto-generated if not provided)
        """
        if metadata is None:
            metadata = {}
        
        # Get embedding
        embedding = self._get_embedding(text)
        
        # Generate document ID if not provided
        if doc_id is None:
            doc_id = f"doc_{len(self.collection.get()['ids'])}"
        
        # Add to Chroma collection
        self.collection.add(
            embeddings=[embedding],
            documents=[text],
            metadatas=[metadata],
            ids=[doc_id]
        )
        
        print(f"Added document to Chroma: {doc_id}")
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None, ids: List[str] = None):
        """
        Add multiple documents to Chroma
        
        Args:
            texts: List of document texts
            metadatas: List of metadata dictionaries (optional)
            ids: List of document IDs (optional)
        """
        if metadatas is None:
            metadatas = [{}] * len(texts)
        
        if ids is None:
            existing_count = len(self.collection.get()['ids'])
            ids = [f"doc_{existing_count + i}" for i in range(len(texts))]
        
        # Get embeddings for all documents
        embeddings = []
        for text in texts:
            embedding = self._get_embedding(text)
            embeddings.append(embedding)
        
        # Add to Chroma collection
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"Added {len(texts)} documents to Chroma")
    
    def add_documents_from_file(self, file_path: str):
        """Add documents from a JSON file"""
        import json
        
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        texts = []
        metadatas = []
        ids = []
        
        if isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, dict):
                    text = item.get('text', item.get('content', item.get('output', '')))
                    metadata = {k: v for k, v in item.items() if k not in ['text', 'content', 'output']}
                    if text:
                        texts.append(text)
                        metadatas.append(metadata)
                        ids.append(f"file_{i}")
                else:
                    texts.append(str(item))
                    metadatas.append({"source": "file"})
                    ids.append(f"file_{i}")
        
        if texts:
            self.add_documents(texts, metadatas, ids)
    
    def retrieve(self, query: str, top_k: int = 3, filter_metadata: Dict = None) -> List[Tuple[str, float, Dict]]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: Query text
            top_k: Number of results to return
            filter_metadata: Optional metadata filter
            
        Returns:
            List of tuples: (document_text, distance, metadata)
        """
        # Get query embedding
        query_embedding = self._get_embedding(query)
        
        # Query Chroma collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata  # Optional metadata filtering
        )
        
        # Format results
        retrieved = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                doc_text = results['documents'][0][i]
                distance = results['distances'][0][i] if 'distances' in results else 0.0
                metadata = results['metadatas'][0][i] if 'metadatas' in results else {}
                doc_id = results['ids'][0][i] if 'ids' in results else f"doc_{i}"
                
                # Convert distance to similarity score (Chroma uses distance, lower is better)
                similarity = 1.0 / (1.0 + distance) if distance > 0 else 1.0
                
                retrieved.append((doc_text, similarity, metadata))
        
        return retrieved
    
    def get_context(self, query: str, top_k: int = 3) -> str:
        """Get formatted context string from retrieved documents"""
        retrieved = self.retrieve(query, top_k)
        
        if not retrieved:
            return ""
        
        context_parts = []
        for i, (doc, score, metadata) in enumerate(retrieved, 1):
            source = metadata.get('source', 'Knowledge Base')
            context_parts.append(f"[Context {i} from {source} (relevance: {score:.2f})]\n{doc}")
        
        return "\n\n".join(context_parts)
    
    def delete_document(self, doc_id: str):
        """Delete a document from the collection"""
        self.collection.delete(ids=[doc_id])
        print(f"Deleted document: {doc_id}")
    
    def delete_all(self):
        """Delete all documents from the collection"""
        all_ids = self.collection.get()['ids']
        if all_ids:
            self.collection.delete(ids=all_ids)
            print(f"Deleted {len(all_ids)} documents")
    
    def get_collection_info(self) -> Dict:
        """Get information about the collection"""
        collection_data = self.collection.get()
        return {
            "total_documents": len(collection_data['ids']),
            "collection_name": self.collection_name,
            "embedding_model": self.embedding_model
        }
    
    def search_by_metadata(self, metadata_filter: Dict, limit: int = 10) -> List[Dict]:
        """Search documents by metadata"""
        results = self.collection.get(
            where=metadata_filter,
            limit=limit
        )
        
        documents = []
        if results['ids']:
            for i in range(len(results['ids'])):
                documents.append({
                    "id": results['ids'][i],
                    "text": results['documents'][i],
                    "metadata": results['metadatas'][i] if 'metadatas' in results else {}
                })
        
        return documents
    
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
                "text": "RAG (Retrieval-Augmented Generation) enhances the chatbot by retrieving relevant context from a knowledge base before generating responses. This allows the chatbot to provide more accurate and contextually relevant answers. ChromaDB is used as the vector store for efficient similarity search.",
                "metadata": {"source": "RAG System", "category": "Technology"}
            },
            {
                "text": "The content generator module can create stories, articles, poems, and other creative content. It uses NLP libraries like NLTK and spaCy for text processing and keyword extraction.",
                "metadata": {"source": "Content Generation", "category": "Features"}
            },
            {
                "text": "The system architecture includes: 1) Fine-tuning module for model training, 2) Inference engine for chat, 3) Content generator for creative content, 4) RAG system for knowledge retrieval using ChromaDB, 5) Web interface built with Streamlit.",
                "metadata": {"source": "System Architecture", "category": "Architecture"}
            }
        ]
        
        texts = [doc["text"] for doc in default_docs]
        metadatas = [doc["metadata"] for doc in default_docs]
        
        self.add_documents(texts, metadatas)
        print("Initialized default knowledge base in Chroma")


# Backward compatibility alias
RAGSystem = RAGSystemChroma


if __name__ == "__main__":
    # Test the Chroma RAG system
    if not CHROMA_AVAILABLE:
        print("Please install ChromaDB: pip install chromadb")
        exit(1)
    
    rag = RAGSystemChroma()
    
    # Initialize with default knowledge
    if rag.get_collection_info()["total_documents"] == 0:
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
    
    # Show collection info
    print(f"\nCollection Info: {rag.get_collection_info()}")

