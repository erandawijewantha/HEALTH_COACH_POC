# utils.py
# Utility functions for logging, embeddings, and tools used by the agent workflow

import logging
import os
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")

# Setup logging to file and console
def setup_logger():
    """
    Setup basic logger that writes to health_coach.log and console.
    Returns logger object.
    """
    logger = logging.getLogger("health_coach")
    logger.setLevel(logging.INFO)
    
    # File handler
    file_handler = logging.FileHandler("outputs/logs/health_coach.log")
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers if not already added
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger

# Initialize logger
logger = setup_logger()

# Global embedding model (loaded once)
_embedding_model = None

def get_embedding_model():
    """
    Load and return the sentence transformer model.
    Uses all-MiniLM-L6-v2 which is fast on CPU.
    """
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading embedding model: sentence-transformers/all-MiniLM-L6-v2")
        try:
            _embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {str(e)}")
            raise
    return _embedding_model

def get_embeddings(texts: List[str]) -> np.ndarray:
    """
    Get embeddings for a list of texts.
    Returns numpy array of shape (len(texts), embedding_dim).
    """
    try:
        model = get_embedding_model()
        embeddings = model.encode(texts, show_progress_bar=False)
        return embeddings
    except Exception as e:
        logger.error(f"Error getting embeddings: {str(e)}")
        raise

# RAG Tool - retrieves relevant documents from FAISS index
def rag_tool(query: str, top_k: int = 3) -> str:
    """
    RAG retrieval tool that searches FAISS index for relevant medical knowledge.
    
    Args:
        query: user query string
        top_k: number of top documents to return
    
    Returns:
        string with concatenated relevant documents
    """
    try:
        logger.info(f"RAG tool called with query: {query[:50]}...")
        
        # Load FAISS index and metadata
        index_path = "data/vector_store/faiss_index.bin"
        metadata_path = "data/vector_store/metadata.pkl"
        
        if not os.path.exists(index_path) or not os.path.exists(metadata_path):
            logger.error("FAISS index not found. Run rag_setup.py first.")
            return "Error: Knowledge base not initialized. Please run rag_setup.py first."
        
        # Load index
        index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        # Get query embedding
        query_embedding = get_embeddings([query])[0]
        query_embedding = np.array([query_embedding]).astype('float32')
        
        # Search
        distances, indices = index.search(query_embedding, top_k)
        
        # Retrieve documents
        results = []
        for idx in indices[0]:
            if idx < len(metadata):
                results.append(metadata[idx]['text'])
        
        retrieved_text = "\n\n---\n\n".join(results)
        logger.info(f"RAG tool retrieved {len(results)} documents")
        
        return retrieved_text
    
    except Exception as e:
        logger.error(f"Error in RAG tool: {str(e)}")
        return f"Error retrieving documents: {str(e)}"

# Ontology Tool - queries the health ontology graph
def ontology_tool(entity: str) -> str:
    """
    Query the health ontology for relationships and constraints.
    
    Args:
        entity: health entity to query (e.g., "exercise", "sleep", "hydration")
    
    Returns:
        string with relevant relationships and constraints
    """
    try:
        logger.info(f"Ontology tool called for entity: {entity}")
        
        # Import here to avoid circular dependency
        from src.core.ontology import query_ontology
        
        result = query_ontology(entity)
        logger.info(f"Ontology query returned {len(result)} characters")
        
        return result
    
    except Exception as e:
        logger.error(f"Error in ontology tool: {str(e)}")
        return f"Error querying ontology: {str(e)}"

# Recommendation Tool - generates personalized recommendations
def recommendation_tool(user_profile: Dict[str, Any], goal: str) -> str:
    """
    Generate personalized health recommendations based on user profile and goal.
    Uses cosine similarity between user state and goal state.
    
    Args:
        user_profile: dictionary with user health data
        goal: user's health goal (e.g., "improve sleep quality")
    
    Returns:
        string with personalized recommendations
    """
    try:
        logger.info(f"Recommendation tool called for goal: {goal}")
        
        # Create user state text
        user_state = f"Current state: {user_profile.get('sleep_duration', 'unknown')} hours sleep, "
        user_state += f"{user_profile.get('physical_activity_level', 'unknown')} activity, "
        user_state += f"stress level {user_profile.get('stress_level', 'unknown')}, "
        user_state += f"heart rate {user_profile.get('heart_rate', 'unknown')} bpm"
        
        # Goal states (predefined common goals)
        goal_states = {
            "improve sleep quality": "8 hours sleep, moderate activity, low stress, normal heart rate",
            "increase energy": "7-8 hours sleep, high activity, low stress, healthy heart rate",
            "reduce stress": "8 hours sleep, moderate activity, very low stress, calm heart rate",
            "improve fitness": "7 hours sleep, high activity, moderate stress, elevated heart rate",
            "maintain health": "7-8 hours sleep, moderate activity, low stress, normal heart rate"
        }
        
        # Find most similar goal or use the goal text directly
        goal_text = goal_states.get(goal.lower(), goal)
        
        # Get embeddings
        user_embedding = get_embeddings([user_state])[0]
        goal_embedding = get_embeddings([goal_text])[0]
        
        # Calculate cosine similarity
        similarity = np.dot(user_embedding, goal_embedding) / (
            np.linalg.norm(user_embedding) * np.linalg.norm(goal_embedding)
        )
        
        logger.info(f"User-goal similarity: {similarity:.3f}")
        
        # Generate recommendation based on similarity
        if similarity > 0.8:
            rec = "You are close to your goal! Focus on maintaining your current habits."
        elif similarity > 0.6:
            rec = "You are making progress. Consider small adjustments to reach your goal faster."
        else:
            rec = "There is room for improvement. Significant lifestyle changes may be needed."
        
        return rec
    
    except Exception as e:
        logger.error(f"Error in recommendation tool: {str(e)}")
        return f"Error generating recommendations: {str(e)}"

def add_medical_disclaimer(text: str) -> str:
    """
    Add medical disclaimer to any health advice output.
    This is a guardrail to ensure users know this is not medical advice.
    
    Args:
        text: the health advice or recommendation text
    
    Returns:
        text with disclaimer appended
    """
    disclaimer = "\n\n⚠️ IMPORTANT DISCLAIMER: I am not a doctor. This is not medical advice. " \
                "Please consult with a qualified healthcare professional before making any " \
                "changes to your health routine, especially if you have existing medical conditions."
    
    return text + disclaimer

# Helper function to format user profile for context
def format_user_profile(profile: Dict[str, Any]) -> str:
    """
    Format user profile dictionary into readable text for LLM context.
    
    Args:
        profile: user profile dictionary
    
    Returns:
        formatted string
    """
    formatted = "USER PROFILE:\n"
    for key, value in profile.items():
        # Convert snake_case to Title Case
        readable_key = key.replace('_', ' ').title()
        formatted += f"  - {readable_key}: {value}\n"
    
    return formatted