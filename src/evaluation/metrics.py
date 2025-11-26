# evaluation.py
# Comprehensive evaluation suite for the health coach system

import time
import numpy as np
from typing import List, Dict, Any
import json
from sklearn.metrics.pairwise import cosine_similarity
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk
from src.agents.workflow import run_health_coach_agent
from src.core.database import get_all_person_ids, get_user_profile
from src.utils.helpers import logger, get_embeddings

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Simulated test queries for evaluation
TEST_QUERIES = [
    "How can I improve my sleep quality?",
    "What exercise routine is best for me?",
    "How can I reduce my stress levels?",
    "What should I do to increase my energy?",
    "How many steps should I walk daily?",
    "What can I do about my fatigue?",
    "How can I improve my heart health?",
    "What diet changes should I make?",
    "How can I maintain a healthy weight?",
    "What activities help with better sleep?"
]

# Reference answers for BLEU score calculation
REFERENCE_ANSWERS = {
    "How can I improve my sleep quality?": "maintain consistent sleep schedule get 7-8 hours sleep create dark quiet environment avoid caffeine evening exercise regularly manage stress",
    "What exercise routine is best for me?": "aim 150 minutes moderate aerobic activity weekly include strength training flexibility exercises start gradually increase intensity stay hydrated",
    "How can I reduce my stress levels?": "practice relaxation techniques regular exercise adequate sleep healthy diet social support mindfulness meditation time management seek professional help",
    "What should I do to increase my energy?": "get quality sleep regular physical activity balanced nutrition stay hydrated manage stress maintain healthy weight avoid excessive caffeine",
    "How many steps should I walk daily?": "aim 7000-10000 steps daily start current level gradually increase walking breaks throughout day brisk walking better health benefits",
    "What can I do about my fatigue?": "ensure adequate sleep quality regular exercise proper nutrition hydration check medical conditions manage stress consistent sleep schedule",
    "How can I improve my heart health?": "regular cardiovascular exercise healthy diet maintain healthy weight avoid smoking limit alcohol manage stress regular checkups monitor blood pressure",
    "What diet changes should I make?": "increase fruits vegetables whole grains lean proteins healthy fats reduce processed foods sugar sodium stay hydrated portion control balanced meals",
    "How can I maintain a healthy weight?": "balanced diet regular exercise portion control adequate sleep stress management avoid processed foods stay hydrated consistent meal times",
    "What activities help with better sleep?": "regular exercise avoid evening caffeine relaxation techniques consistent schedule comfortable environment limit screen time before bed manage stress"
}

def calculate_latency(person_id: int, query: str) -> float:
    """
    Measure end-to-end latency for a single query.
    
    Args:
        person_id: user person ID
        query: health query string
    
    Returns:
        latency in seconds
    """
    start_time = time.time()
    
    try:
        result = run_health_coach_agent(query, person_id)
        end_time = time.time()
        latency = end_time - start_time
        
        return latency
    
    except Exception as e:
        logger.error(f"Error measuring latency: {str(e)}")
        return -1.0

def calculate_recommendation_relevance(response: str, query: str) -> float:
    """
    Calculate relevance score using cosine similarity between response and query embeddings.
    
    Args:
        response: agent's response
        query: original query
    
    Returns:
        relevance score (0-1)
    """
    try:
        # Get embeddings
        response_embedding = get_embeddings([response])[0].reshape(1, -1)
        query_embedding = get_embeddings([query])[0].reshape(1, -1)
        
        # Calculate cosine similarity
        similarity = cosine_similarity(query_embedding, response_embedding)[0][0]
        
        return float(similarity)
    
    except Exception as e:
        logger.error(f"Error calculating relevance: {str(e)}")
        return 0.0

def calculate_bleu_score(response: str, reference: str) -> float:
    """
    Calculate BLEU score for response quality.
    
    Args:
        response: generated response
        reference: reference answer
    
    Returns:
        BLEU score (0-1)
    """
    try:
        # Tokenize
        response_tokens = response.lower().split()
        reference_tokens = reference.lower().split()
        
        # Calculate BLEU with smoothing
        smoothing = SmoothingFunction().method1
        score = sentence_bleu([reference_tokens], response_tokens, smoothing_function=smoothing)
        
        return float(score)
    
    except Exception as e:
        logger.error(f"Error calculating BLEU: {str(e)}")
        return 0.0

def simulate_user_trust_score(response: str, has_disclaimer: bool, has_reasoning: bool) -> float:
    """
    Simulate user trust score based on response characteristics.
    
    Args:
        response: agent's response
        has_disclaimer: whether response includes medical disclaimer
        has_reasoning: whether reasoning is provided
    
    Returns:
        trust score (0-1)
    """
    score = 0.5  # Base score
    
    # Add points for disclaimer (safety)
    if has_disclaimer:
        score += 0.2
    
    # Add points for reasoning transparency
    if has_reasoning:
        score += 0.15
    
    # Add points for response length (comprehensive answers)
    if len(response) > 200:
        score += 0.1
    
    # Add points for actionable content (contains action words)
    action_words = ['should', 'can', 'try', 'consider', 'aim', 'maintain', 'increase', 'reduce', 'avoid']
    action_count = sum(1 for word in action_words if word in response.lower())
    score += min(0.05 * action_count, 0.15)
    
    # Cap at 1.0
    return min(score, 1.0)

def run_evaluation(num_users: int = 50) -> Dict[str, Any]:
    """
    Run comprehensive evaluation on multiple users and queries.
    
    Args:
        num_users: number of simulated users to evaluate
    
    Returns:
        dictionary with evaluation results
    """
    logger.info(f"Starting evaluation with {num_users} simulated users")
    
    # Get available person IDs
    person_ids = get_all_person_ids()
    
    if not person_ids:
        logger.error("No person IDs found in database")
        return {"error": "No data available"}
    
    # Limit to available users
    num_users = min(num_users, len(person_ids))
    
    # Results storage
    latencies = []
    relevance_scores = []
    bleu_scores = []
    trust_scores = []
    token_counts = []
    
    evaluation_details = []
    
    logger.info(f"Evaluating {num_users} users with {len(TEST_QUERIES)} queries each")
    
    # Run evaluation
    for i in range(num_users):
        person_id = person_ids[i % len(person_ids)]
        
        # Select a query (cycle through test queries)
        query = TEST_QUERIES[i % len(TEST_QUERIES)]
        
        logger.info(f"Evaluating user {i+1}/{num_users}: Person ID {person_id}, Query: {query[:50]}...")
        
        try:
            # Measure latency
            start_time = time.time()
            result = run_health_coach_agent(query, person_id)
            latency = time.time() - start_time
            
            latencies.append(latency)
            
            # Get response
            response = result.get("final_response", "")
            recommendations = result.get("recommendations", "")
            
            # Calculate relevance
            relevance = calculate_recommendation_relevance(response, query)
            relevance_scores.append(relevance)
            
            # Calculate BLEU score (if reference exists)
            if query in REFERENCE_ANSWERS:
                bleu = calculate_bleu_score(recommendations, REFERENCE_ANSWERS[query])
                bleu_scores.append(bleu)
            
            # Calculate trust score
            has_disclaimer = "not a doctor" in response.lower() or "medical advice" in response.lower()
            has_reasoning = len(result.get("analyzer_reasoning", "")) > 0
            trust = simulate_user_trust_score(response, has_disclaimer, has_reasoning)
            trust_scores.append(trust)
            
            # Estimate token count (rough approximation: words * 1.3)
            token_count = int(len(response.split()) * 1.3)
            token_counts.append(token_count)
            
            # Store details
            evaluation_details.append({
                "user_id": i + 1,
                "person_id": person_id,
                "query": query,
                "latency_seconds": round(latency, 3),
                "relevance_score": round(relevance, 3),
                "bleu_score": round(bleu, 3) if query in REFERENCE_ANSWERS else None,
                "trust_score": round(trust, 3),
                "token_count": token_count
            })
        
        except Exception as e:
            logger.error(f"Error evaluating user {i+1}: {str(e)}")
            continue
    
    # Calculate statistics
    results = {
        "total_evaluations": len(latencies),
        "latency": {
            "mean_seconds": round(float(np.mean(latencies)), 3),
            "median_seconds": round(float(np.median(latencies)), 3),
            "p95_seconds": round(float(np.percentile(latencies, 95)), 3),
            "p99_seconds": round(float(np.percentile(latencies, 99)), 3),
            "min_seconds": round(float(np.min(latencies)), 3),
            "max_seconds": round(float(np.max(latencies)), 3)
        },
        "relevance": {
            "mean_score": round(float(np.mean(relevance_scores)), 3),
            "median_score": round(float(np.median(relevance_scores)), 3),
            "std_dev": round(float(np.std(relevance_scores)), 3)
        },
        "bleu": {
            "mean_score": round(float(np.mean(bleu_scores)), 3) if bleu_scores else 0,
            "median_score": round(float(np.median(bleu_scores)), 3) if bleu_scores else 0,
            "std_dev": round(float(np.std(bleu_scores)), 3) if bleu_scores else 0
        },
        "trust": {
            "mean_score": round(float(np.mean(trust_scores)), 3),
            "median_score": round(float(np.median(trust_scores)), 3),
            "std_dev": round(float(np.std(trust_scores)), 3)
        },
        "token_usage": {
            "mean_tokens": round(float(np.mean(token_counts)), 1),
            "total_tokens": int(np.sum(token_counts)),
            "max_tokens": int(np.max(token_counts))
        },
        "evaluation_details": evaluation_details
    }
    
    logger.info("Evaluation completed successfully")
    
    return results

def print_evaluation_report(results: Dict[str, Any]):
    """
    Print formatted evaluation report to console.
    
    Args:
        results: evaluation results dictionary
    """
    print("\n" + "="*80)
    print("HEALTH COACH EVALUATION REPORT")
    print("="*80)
    
    print(f"\nTotal Evaluations: {results['total_evaluations']}")
    
    print("\n--- LATENCY METRICS ---")
    print(f"Mean:     {results['latency']['mean_seconds']} seconds")
    print(f"Median:   {results['latency']['median_seconds']} seconds")
    print(f"P95:      {results['latency']['p95_seconds']} seconds")
    print(f"P99:      {results['latency']['p99_seconds']} seconds")
    print(f"Min:      {results['latency']['min_seconds']} seconds")
    print(f"Max:      {results['latency']['max_seconds']} seconds")
    
    print("\n--- RELEVANCE SCORES (Cosine Similarity) ---")
    print(f"Mean:     {results['relevance']['mean_score']}")
    print(f"Median:   {results['relevance']['median_score']}")
    print(f"Std Dev:  {results['relevance']['std_dev']}")
    
    print("\n--- BLEU SCORES (Explanation Quality) ---")
    print(f"Mean:     {results['bleu']['mean_score']}")
    print(f"Median:   {results['bleu']['median_score']}")
    print(f"Std Dev:  {results['bleu']['std_dev']}")
    
    print("\n--- SIMULATED USER TRUST SCORES ---")
    print(f"Mean:     {results['trust']['mean_score']}")
    print(f"Median:   {results['trust']['median_score']}")
    print(f"Std Dev:  {results['trust']['std_dev']}")
    
    print("\n--- TOKEN USAGE ---")
    print(f"Mean per query:  {results['token_usage']['mean_tokens']} tokens")
    print(f"Total tokens:    {results['token_usage']['total_tokens']} tokens")
    print(f"Max tokens:      {results['token_usage']['max_tokens']} tokens")
    
    print("\n" + "="*80)

def save_evaluation_report(results: Dict[str, Any], filename: str = "outputs/evaluation/evaluation_report.json"):
    """
    Save evaluation results to JSON file.

    Args:
        results: evaluation results dictionary
        filename: output filename
    """
    try:
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)

        logger.info(f"Evaluation report saved to {filename}")
        print(f"\nDetailed report saved to: {filename}")
    
    except Exception as e:
        logger.error(f"Error saving report: {str(e)}")

def main():
    """
    Main function to run evaluation.
    """
    try:
        logger.info("="*80)
        logger.info("Starting Health Coach Evaluation Suite")
        logger.info("="*80)
        
        # Run evaluation with 50 simulated users
        results = run_evaluation(num_users=50)
        
        # Print report
        print_evaluation_report(results)
        
        # Save to file
        save_evaluation_report(results)
        
        logger.info("Evaluation complete!")
    
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()