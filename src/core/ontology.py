# ontology.py
# Simple health ontology using NetworkX graph with nodes and edges representing health relationships

import networkx as nx
from typing import List, Dict, Any
import logging

# Get logger
logger = logging.getLogger("health_coach")

# Global ontology graph
_ontology_graph = None

def build_ontology() -> nx.DiGraph:
    """
    Build a simple directed graph representing health relationships.
    Nodes = health entities (sleep, exercise, stress, etc.)
    Edges = relationships with type (causes, improves, requires, etc.)
    
    Returns:
        NetworkX directed graph
    """
    logger.info("Building health ontology graph")
    
    # Create directed graph
    G = nx.DiGraph()
    
    # Add nodes (health entities)
    nodes = [
        "sleep_quality",
        "sleep_duration",
        "exercise",
        "physical_activity",
        "stress_level",
        "heart_rate",
        "blood_pressure",
        "hydration",
        "nutrition",
        "fatigue",
        "energy_level",
        "mood",
        "cognitive_function",
        "weight",
        "bmi",
        "cardiovascular_health",
        "immune_system",
        "recovery",
        "muscle_strength",
        "flexibility",
        "endurance",
        "mental_health",
        "anxiety",
        "depression",
        "chronic_disease_risk"
    ]
    
    G.add_nodes_from(nodes)
    
    # Add edges (relationships with type and strength)
    # Format: (source, target, relationship_type, strength, description)
    edges = [
        # Sleep relationships
        ("sleep_duration", "sleep_quality", "improves", 0.8, "Adequate sleep duration improves sleep quality"),
        ("sleep_quality", "energy_level", "improves", 0.9, "Good sleep quality increases energy"),
        ("sleep_quality", "cognitive_function", "improves", 0.85, "Quality sleep enhances cognition"),
        ("sleep_quality", "mood", "improves", 0.8, "Good sleep improves mood"),
        ("sleep_duration", "fatigue", "reduces", 0.85, "Sufficient sleep reduces fatigue"),
        ("sleep_quality", "immune_system", "strengthens", 0.7, "Quality sleep boosts immunity"),
        
        # Exercise relationships
        ("exercise", "cardiovascular_health", "improves", 0.9, "Exercise improves heart health"),
        ("exercise", "sleep_quality", "improves", 0.75, "Regular exercise improves sleep"),
        ("exercise", "stress_level", "reduces", 0.8, "Exercise reduces stress"),
        ("exercise", "mood", "improves", 0.85, "Exercise boosts mood"),
        ("exercise", "energy_level", "improves", 0.7, "Regular exercise increases energy"),
        ("exercise", "weight", "regulates", 0.8, "Exercise helps maintain healthy weight"),
        ("physical_activity", "muscle_strength", "improves", 0.9, "Activity builds strength"),
        ("physical_activity", "endurance", "improves", 0.85, "Activity improves endurance"),
        
        # Stress relationships
        ("stress_level", "sleep_quality", "impairs", 0.8, "High stress disrupts sleep"),
        ("stress_level", "heart_rate", "increases", 0.75, "Stress elevates heart rate"),
        ("stress_level", "blood_pressure", "increases", 0.8, "Stress raises blood pressure"),
        ("stress_level", "immune_system", "weakens", 0.7, "Chronic stress weakens immunity"),
        ("stress_level", "fatigue", "increases", 0.75, "Stress causes fatigue"),
        ("stress_level", "anxiety", "increases", 0.9, "Stress increases anxiety"),
        
        # Hydration relationships
        ("hydration", "energy_level", "improves", 0.75, "Proper hydration boosts energy"),
        ("hydration", "cognitive_function", "improves", 0.7, "Hydration supports brain function"),
        ("hydration", "fatigue", "reduces", 0.7, "Hydration reduces fatigue"),
        ("hydration", "exercise", "supports", 0.8, "Hydration is essential for exercise"),
        
        # Nutrition relationships
        ("nutrition", "energy_level", "improves", 0.85, "Good nutrition provides energy"),
        ("nutrition", "immune_system", "strengthens", 0.8, "Nutrition supports immunity"),
        ("nutrition", "weight", "regulates", 0.85, "Nutrition affects weight"),
        ("nutrition", "cardiovascular_health", "improves", 0.75, "Healthy diet supports heart"),
        ("nutrition", "mood", "improves", 0.7, "Good nutrition affects mood"),
        
        # Heart health relationships
        ("heart_rate", "cardiovascular_health", "indicates", 0.8, "Heart rate indicates heart health"),
        ("blood_pressure", "cardiovascular_health", "indicates", 0.85, "BP indicates heart health"),
        ("cardiovascular_health", "chronic_disease_risk", "reduces", 0.9, "Heart health reduces disease risk"),
        
        # Mental health relationships
        ("anxiety", "mental_health", "impairs", 0.85, "Anxiety affects mental health"),
        ("depression", "mental_health", "impairs", 0.9, "Depression affects mental health"),
        ("mood", "mental_health", "indicates", 0.8, "Mood reflects mental health"),
        ("mental_health", "sleep_quality", "affects", 0.75, "Mental health impacts sleep"),
        
        # Recovery relationships
        ("recovery", "muscle_strength", "improves", 0.8, "Recovery builds muscle"),
        ("sleep_quality", "recovery", "improves", 0.85, "Sleep aids recovery"),
        ("nutrition", "recovery", "supports", 0.8, "Nutrition supports recovery"),
        
        # Additional cross-relationships
        ("fatigue", "exercise", "impairs", 0.7, "Fatigue reduces exercise capacity"),
        ("energy_level", "physical_activity", "enables", 0.8, "Energy enables activity"),
    ]
    
    # Add edges with attributes
    for source, target, rel_type, strength, description in edges:
        G.add_edge(source, target, 
                  relationship=rel_type, 
                  strength=strength, 
                  description=description)
    
    logger.info(f"Ontology built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    
    return G

def get_ontology() -> nx.DiGraph:
    """
    Get or create the ontology graph (singleton pattern).
    
    Returns:
        NetworkX directed graph
    """
    global _ontology_graph
    if _ontology_graph is None:
        _ontology_graph = build_ontology()
    return _ontology_graph

def query_ontology(entity: str) -> str:
    """
    Query the ontology for relationships involving a specific entity.
    Returns outgoing and incoming relationships.
    
    Args:
        entity: health entity name (e.g., "sleep_quality", "exercise")
    
    Returns:
        formatted string with relationships and constraints
    """
    try:
        G = get_ontology()
        
        # Normalize entity name (lowercase, replace spaces with underscores)
        entity = entity.lower().replace(' ', '_')
        
        # Check if entity exists
        if entity not in G.nodes():
            # Try to find similar entities
            similar = [n for n in G.nodes() if entity in n or n in entity]
            if similar:
                return f"Entity '{entity}' not found. Did you mean: {', '.join(similar[:3])}?"
            else:
                return f"Entity '{entity}' not found in ontology."
        
        result = f"ONTOLOGY RELATIONSHIPS FOR '{entity}':\n\n"
        
        # Get outgoing relationships (entity affects what)
        outgoing = list(G.out_edges(entity, data=True))
        if outgoing:
            result += "OUTGOING EFFECTS:\n"
            for source, target, data in outgoing:
                rel = data.get('relationship', 'related_to')
                strength = data.get('strength', 0.5)
                desc = data.get('description', '')
                result += f"  - {source} --[{rel} ({strength:.2f})]-> {target}\n"
                result += f"    Description: {desc}\n"
        
        # Get incoming relationships (what affects entity)
        incoming = list(G.in_edges(entity, data=True))
        if incoming:
            result += "\nINCOMING INFLUENCES:\n"
            for source, target, data in incoming:
                rel = data.get('relationship', 'related_to')
                strength = data.get('strength', 0.5)
                desc = data.get('description', '')
                result += f"  - {source} --[{rel} ({strength:.2f})]-> {target}\n"
                result += f"    Description: {desc}\n"
        
        # Get constraints (edges with strength < 0 would be contraindications)
        result += "\nMEDICAL CONSTRAINTS:\n"
        result += "  - Always consult healthcare provider before major lifestyle changes\n"
        result += "  - Gradual progression is safer than sudden changes\n"
        result += "  - Individual variation exists - monitor your body's response\n"
        
        return result
    
    except Exception as e:
        logger.error(f"Error querying ontology: {str(e)}")
        return f"Error querying ontology: {str(e)}"

def get_related_entities(entity: str, max_depth: int = 2) -> List[str]:
    """
    Get all entities related to the given entity within max_depth.
    Useful for expanding context.
    
    Args:
        entity: starting entity
        max_depth: maximum depth to traverse
    
    Returns:
        list of related entity names
    """
    try:
        G = get_ontology()
        entity = entity.lower().replace(' ', '_')
        
        if entity not in G.nodes():
            return []
        
        # BFS to find related nodes
        related = set()
        visited = set([entity])
        queue = [(entity, 0)]  # (node, depth)
        
        while queue:
            current, depth = queue.pop(0)
            
            if depth < max_depth:
                # Get neighbors (both directions)
                neighbors = list(G.successors(current)) + list(G.predecessors(current))
                
                for neighbor in neighbors:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        related.add(neighbor)
                        queue.append((neighbor, depth + 1))
        
        return list(related)
    
    except Exception as e:
        logger.error(f"Error getting related entities: {str(e)}")
        return []