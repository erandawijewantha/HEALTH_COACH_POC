from typing import TypedDict, List, Dict, Any, Annotated
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
import os
from dotenv import load_dotenv

from src.utils.helpers import logger, rag_tool, ontology_tool, recommendation_tool, format_user_profile, add_medical_disclaimer
from src.core.database import get_user_profile

# Load environment variables
load_dotenv("config/.env")

# Initialize Groq LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# Define the agent state
class AgentState(TypedDict):
    """
    State object passed between agent nodes.
    Contains all information needed for the workflow.
    """
    user_query: str
    user_profile: Dict[str, Any]
    person_id: int
    
    # Reasoning traces from each node
    analyzer_reasoning: str
    retriever_reasoning: str
    recommender_reasoning: str
    
    # Retrieved information
    retrieved_documents: str
    ontology_info: str
    
    # Final output
    recommendations: str
    final_response: str

def analyzer_node(state: AgentState) -> AgentState:
    """
    Analyzer node - analyzes user query and profile using ReAct reasoning.
    Observes the user query and profile, thinks about what's needed, acts by extracting key entities.
    
    Args:
        state: current agent state
    
    Returns:
        updated state with analyzer reasoning
    """
    try:
        logger.info("Analyzer node started")
        
        user_query = state.get("user_query", "")
        user_profile = state.get("user_profile", {})
        
        # Build context for analyzer
        profile_text = format_user_profile(user_profile)
        
        # ReAct prompt for analyzer
        system_prompt = """You are a health data analyzer using ReAct (Reason-Act) methodology.

Your task: Analyze the user's health query and profile to identify:
1. Key health entities mentioned (sleep, exercise, stress, nutrition, etc.)
2. User's current health status and concerns
3. What information will be needed to answer the query

Use ReAct format:
OBSERVATION: [What you observe from the query and profile]
THOUGHT: [Your reasoning about what's important]
ACTION: [What entities/topics need to be researched]

Be specific and focus on medical relevance."""

        user_prompt = f"""USER QUERY: {user_query}

{profile_text}

Analyze this query and profile using ReAct reasoning. Identify key health entities and concerns."""

        # Call LLM
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = llm.invoke(messages)
        analyzer_reasoning = response.content
        
        logger.info(f"Analyzer reasoning generated: {len(analyzer_reasoning)} chars")
        
        # Update state
        state["analyzer_reasoning"] = analyzer_reasoning
        
        return state
    
    except Exception as e:
        logger.error(f"Error in analyzer node: {str(e)}")
        state["analyzer_reasoning"] = f"Error in analysis: {str(e)}"
        return state

def retriever_node(state: AgentState) -> AgentState:
    """
    Retriever node - retrieves relevant medical knowledge and ontology information.
    Uses RAG and ontology tools based on analyzer output.
    
    Args:
        state: current agent state
    
    Returns:
        updated state with retrieved information
    """
    try:
        logger.info("Retriever node started")
        
        user_query = state.get("user_query", "")
        analyzer_reasoning = state.get("analyzer_reasoning", "")
        
        # Extract key entities from analyzer reasoning (simple keyword extraction)
        # In production, could use NER or more sophisticated extraction
        keywords = ["sleep", "exercise", "stress", "nutrition", "hydration", "heart", "fatigue", "energy"]
        mentioned_entities = [kw for kw in keywords if kw.lower() in user_query.lower() or kw.lower() in analyzer_reasoning.lower()]
        
        if not mentioned_entities:
            # Default to general query
            mentioned_entities = ["health", "wellness"]
        
        logger.info(f"Identified entities: {mentioned_entities}")
        
        # Use RAG tool to retrieve medical knowledge
        retrieved_docs = rag_tool(user_query, top_k=3)
        
        # Use ontology tool for first key entity
        ontology_info = ""
        if mentioned_entities:
            primary_entity = mentioned_entities[0]
            ontology_info = ontology_tool(primary_entity)
        
        # Build retriever reasoning using ReAct format
        retriever_reasoning = f"""OBSERVATION: Identified key entities: {', '.join(mentioned_entities)}

THOUGHT: Need to retrieve medical knowledge about these entities and understand their relationships.

ACTION: Retrieved medical documents and ontology relationships.

RETRIEVED MEDICAL KNOWLEDGE:
{retrieved_docs[:1000]}...

ONTOLOGY RELATIONSHIPS:
{ontology_info[:800]}...
"""
        
        logger.info(f"Retriever reasoning generated: {len(retriever_reasoning)} chars")
        
        # Update state
        state["retriever_reasoning"] = retriever_reasoning
        state["retrieved_documents"] = retrieved_docs
        state["ontology_info"] = ontology_info
        
        return state
    
    except Exception as e:
        logger.error(f"Error in retriever node: {str(e)}")
        state["retriever_reasoning"] = f"Error in retrieval: {str(e)}"
        state["retrieved_documents"] = ""
        state["ontology_info"] = ""
        return state

def recommender_node(state: AgentState) -> AgentState:
    """
    Recommender node - generates personalized recommendations using ReAct reasoning.
    Synthesizes all information to create actionable health advice.
    
    Args:
        state: current agent state
    
    Returns:
        updated state with recommendations and final response
    """
    try:
        logger.info("Recommender node started")
        
        user_query = state.get("user_query", "")
        user_profile = state.get("user_profile", {})
        analyzer_reasoning = state.get("analyzer_reasoning", "")
        retriever_reasoning = state.get("retriever_reasoning", "")
        retrieved_docs = state.get("retrieved_documents", "")
        ontology_info = state.get("ontology_info", "")
        
        # Build comprehensive context
        profile_text = format_user_profile(user_profile)
        
        # Use recommendation tool to get similarity-based recommendations
        user_goal = user_query  # Simple approach - could extract goal more sophisticatedly
        rec_tool_output = recommendation_tool(user_profile, user_goal)
        
        # ReAct prompt for recommender
        system_prompt = """You are a personalized health coach AI using ReAct (Reason-Act) methodology.

Your task: Generate personalized, actionable health recommendations based on:
- User's query and health profile
- Retrieved medical knowledge
- Health relationship ontology
- Analysis from previous reasoning steps

Use ReAct format:
OBSERVATION: [What you observe from all the context]
THOUGHT: [Your reasoning about what recommendations would be best]
ACTION: [Generate specific, actionable recommendations]

Requirements:
1. Be specific and actionable (not vague)
2. Consider user's current state and constraints
3. Prioritize safety and gradual changes
4. Reference medical knowledge when relevant
5. Keep recommendations realistic and achievable
6. Format as clear bullet points or numbered steps"""

        user_prompt = f"""USER QUERY: {user_query}

{profile_text}

ANALYSIS:
{analyzer_reasoning[:500]}

MEDICAL KNOWLEDGE:
{retrieved_docs[:1500]}

HEALTH RELATIONSHIPS:
{ontology_info[:800]}

RECOMMENDATION TOOL OUTPUT:
{rec_tool_output}

Generate personalized health recommendations using ReAct reasoning."""

        # Call LLM
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = llm.invoke(messages)
        recommender_reasoning = response.content
        
        logger.info(f"Recommender reasoning generated: {len(recommender_reasoning)} chars")
        
        # Extract final recommendations (everything after "ACTION:")
        if "ACTION:" in recommender_reasoning:
            recommendations = recommender_reasoning.split("ACTION:")[-1].strip()
        else:
            recommendations = recommender_reasoning
        
        # Add medical disclaimer
        final_response = add_medical_disclaimer(recommendations)
        
        logger.info("Recommender node completed")
        
        # Update state
        state["recommender_reasoning"] = recommender_reasoning
        state["recommendations"] = recommendations
        state["final_response"] = final_response
        
        return state
    
    except Exception as e:
        logger.error(f"Error in recommender node: {str(e)}")
        state["recommender_reasoning"] = f"Error in recommendation: {str(e)}"
        state["recommendations"] = "Unable to generate recommendations due to error."
        state["final_response"] = add_medical_disclaimer("Unable to generate recommendations. Please try again.")
        return state

def build_agent_graph():
    """
    Build the LangGraph workflow.
    Simple linear flow: analyzer -> retriever -> recommender -> end
    
    Returns:
        compiled graph
    """
    logger.info("Building agent workflow graph")
    
    # Create graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("analyzer", analyzer_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("recommender", recommender_node)
    
    # Add edges (linear flow)
    workflow.set_entry_point("analyzer")
    workflow.add_edge("analyzer", "retriever")
    workflow.add_edge("retriever", "recommender")
    workflow.add_edge("recommender", END)
    
    # Compile graph
    app = workflow.compile()
    
    logger.info("Agent workflow graph built successfully")
    
    return app

# Global graph instance
_agent_graph = None

def get_agent_graph():
    """
    Get or create the agent graph (singleton pattern).
    
    Returns:
        compiled LangGraph
    """
    global _agent_graph
    if _agent_graph is None:
        _agent_graph = build_agent_graph()
    return _agent_graph

def run_health_coach_agent(user_query: str, person_id: int) -> Dict[str, Any]:
    """
    Main function to run the health coach agent workflow.
    
    Args:
        user_query: user's health question or request
        person_id: user's person ID from database
    
    Returns:
        dictionary with final response and reasoning traces
    """
    try:
        logger.info(f"Running health coach agent for person_id {person_id}")
        logger.info(f"User query: {user_query}")
        
        # Get user profile from database
        user_profile = get_user_profile(person_id)
        
        if user_profile is None:
            logger.error(f"No profile found for person_id {person_id}")
            return {
                "final_response": add_medical_disclaimer("Error: User profile not found. Please check person ID."),
                "error": "Profile not found"
            }
        
        # Initialize state
        initial_state = {
            "user_query": user_query,
            "user_profile": user_profile,
            "person_id": person_id,
            "analyzer_reasoning": "",
            "retriever_reasoning": "",
            "recommender_reasoning": "",
            "retrieved_documents": "",
            "ontology_info": "",
            "recommendations": "",
            "final_response": ""
        }
        
        # Get graph and run
        graph = get_agent_graph()
        final_state = graph.invoke(initial_state)
        
        logger.info("Agent workflow completed successfully")
        
        # Return results
        return {
            "final_response": final_state.get("final_response", ""),
            "recommendations": final_state.get("recommendations", ""),
            "analyzer_reasoning": final_state.get("analyzer_reasoning", ""),
            "retriever_reasoning": final_state.get("retriever_reasoning", ""),
            "recommender_reasoning": final_state.get("recommender_reasoning", ""),
            "person_id": person_id
        }
    
    except Exception as e:
        logger.error(f"Error running health coach agent: {str(e)}")
        return {
            "final_response": add_medical_disclaimer(f"Error: {str(e)}"),
            "error": str(e)
        }

if __name__ == "__main__":
    # Test the agent
    test_query = "How can I improve my sleep quality?"
    test_person_id = 1
    
    result = run_health_coach_agent(test_query, test_person_id)
    print("\n=== FINAL RESPONSE ===")
    print(result.get("final_response", ""))