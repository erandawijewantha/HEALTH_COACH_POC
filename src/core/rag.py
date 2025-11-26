# rag_setup.py
# Builds FAISS vector index from knowledge base text files

import os
import faiss
import pickle
import numpy as np
from typing import List, Dict
from src.utils.helpers import get_embeddings, logger

def load_knowledge_base() -> List[Dict[str, str]]:
    """
    Load all .txt files from data/kb/ directory.
    Each file is split into chunks for better retrieval.
    
    Returns:
        List of dictionaries with 'text', 'source', 'chunk_id'
    """
    kb_path = "data/kb/"
    
    if not os.path.exists(kb_path):
        logger.error(f"Knowledge base directory not found: {kb_path}")
        raise FileNotFoundError(f"Directory {kb_path} does not exist. Please create it and add .txt files.")
    
    documents = []
    txt_files = [f for f in os.listdir(kb_path) if f.endswith('.txt')]
    
    if not txt_files:
        logger.warning(f"No .txt files found in {kb_path}")
        return documents
    
    logger.info(f"Found {len(txt_files)} text files in knowledge base")
    
    for filename in txt_files:
        filepath = os.path.join(kb_path, filename)
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split into chunks (simple paragraph-based splitting)
            # Each chunk is roughly 500-1000 characters for better retrieval
            chunks = split_into_chunks(content, chunk_size=800, overlap=100)
            
            for i, chunk in enumerate(chunks):
                if chunk.strip():  # Skip empty chunks
                    documents.append({
                        'text': chunk.strip(),
                        'source': filename,
                        'chunk_id': i
                    })
            
            logger.info(f"Loaded {len(chunks)} chunks from {filename}")
        
        except Exception as e:
            logger.error(f"Error loading {filename}: {str(e)}")
            continue
    
    logger.info(f"Total documents loaded: {len(documents)}")
    return documents

def split_into_chunks(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """
    Split text into overlapping chunks.
    Simple character-based splitting with overlap for context preservation.
    
    Args:
        text: full text to split
        chunk_size: target size of each chunk in characters
        overlap: number of overlapping characters between chunks
    
    Returns:
        list of text chunks
    """
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        
        # Try to break at sentence boundary (period followed by space)
        if end < text_length:
            # Look for sentence break within last 100 characters
            search_start = max(start, end - 100)
            last_period = text.rfind('. ', search_start, end)
            
            if last_period != -1 and last_period > start:
                end = last_period + 1  # Include the period
        
        chunk = text[start:end]
        chunks.append(chunk)
        
        # Move start forward (with overlap)
        start = end - overlap
        
        # Avoid infinite loop
        if start >= text_length:
            break
    
    return chunks

def build_faiss_index(documents: List[Dict[str, str]]) -> None:
    """
    Build FAISS index from documents and save to disk.
    Uses CPU-only FAISS with L2 distance.
    
    Args:
        documents: list of document dictionaries
    """
    if not documents:
        logger.error("No documents to index")
        raise ValueError("Cannot build index with no documents")
    
    logger.info("Generating embeddings for all documents...")
    
    # Extract texts
    texts = [doc['text'] for doc in documents]
    
    # Get embeddings
    embeddings = get_embeddings(texts)
    logger.info(f"Generated embeddings with shape: {embeddings.shape}")
    
    # Convert to float32 (FAISS requirement)
    embeddings = embeddings.astype('float32')
    
    # Build FAISS index (using L2 distance)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    
    # Add vectors to index
    index.add(embeddings)
    logger.info(f"Added {index.ntotal} vectors to FAISS index")
    
    # Create output directory
    output_dir = "data/vector_store/"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save index
    index_path = os.path.join(output_dir, "faiss_index.bin")
    faiss.write_index(index, index_path)
    logger.info(f"Saved FAISS index to {index_path}")
    
    # Save metadata (document info for retrieval)
    metadata_path = os.path.join(output_dir, "metadata.pkl")
    with open(metadata_path, 'wb') as f:
        pickle.dump(documents, f)
    logger.info(f"Saved metadata to {metadata_path}")
    
    logger.info("FAISS index build complete!")

def main():
    """
    Main function to build the RAG knowledge base.
    Run this once before starting the application.
    """
    try:
        logger.info("Starting RAG setup...")
        
        # Check if data/kb/ exists
        if not os.path.exists("data/kb/"):
            logger.info("Creating data/kb/ directory...")
            os.makedirs("data/kb/", exist_ok=True)
            logger.warning("Please add .txt files to data/kb/ directory and run this script again.")
            logger.warning("Expected files: Mayo Clinic, NIH, CDC, WHO, Harvard Health, AHA content")
            return
        
        # Load documents
        documents = load_knowledge_base()
        
        if not documents:
            logger.warning("No documents found. Please add .txt files to data/kb/ directory.")
            logger.warning("You need 12 .txt files with medical content from trusted sources.")
            return
        
        # Build index
        build_faiss_index(documents)
        
        logger.info("RAG setup completed successfully!")
        logger.info(f"Indexed {len(documents)} document chunks")
        logger.info("You can now run the application: streamlit run streamlit_app.py")
    
    except Exception as e:
        logger.error(f"Error during RAG setup: {str(e)}")
        raise

if __name__ == "__main__":
    main()