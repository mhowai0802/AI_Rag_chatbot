#!/usr/bin/env python3
"""Script to clear all data from ChromaDB."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    print("Error: chromadb not installed. Install with: pip install chromadb")
    sys.exit(1)

def clear_chromadb():
    """Clear all data from ChromaDB."""
    knowledge_base_dir = project_root / "knowledge_base"
    chroma_db_path = knowledge_base_dir / "chroma_db"
    
    print(f"ChromaDB path: {chroma_db_path}")
    
    if not chroma_db_path.exists():
        print("ChromaDB directory does not exist. Nothing to clear.")
        return
    
    try:
        # Connect to ChromaDB
        client = chromadb.PersistentClient(
            path=str(chroma_db_path),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # List all collections
        collections = client.list_collections()
        print(f"\nFound {len(collections)} collection(s):")
        
        total_deleted = 0
        for collection in collections:
            collection_name = collection.name
            print(f"\nProcessing collection: {collection_name}")
            
            # Get collection
            coll = client.get_collection(name=collection_name)
            
            # Get all IDs
            all_data = coll.get()
            all_ids = all_data.get('ids', [])
            doc_count = len(all_ids)
            
            if doc_count > 0:
                print(f"  Found {doc_count} document(s)")
                
                # Delete all documents
                coll.delete(ids=all_ids)
                print(f"  ✅ Deleted {doc_count} document(s)")
                total_deleted += doc_count
            else:
                print(f"  Collection is empty")
        
        print(f"\n✅ Total documents deleted: {total_deleted}")
        
        # Option to delete the entire database
        print("\nNote: Collection structure remains. To completely remove ChromaDB:")
        print(f"  rm -rf {chroma_db_path}")
        
    except Exception as e:
        print(f"Error clearing ChromaDB: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    print("=" * 60)
    print("ChromaDB Clear Script")
    print("=" * 60)
    
    response = input("\n⚠️  This will delete ALL documents from ChromaDB. Continue? (yes/no): ")
    if response.lower() not in ['yes', 'y']:
        print("Cancelled.")
        sys.exit(0)
    
    clear_chromadb()
    print("\n✅ Done!")

