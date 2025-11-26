# streamlit_app.py
# Streamlit frontend for the health coach application

import streamlit as st
import requests
from src.utils.helpers import logger
import pandas as pd

# API Configuration
API_BASE_URL = "http://127.0.0.1:8000"

# Helper functions for API calls
def get_api_info():
    """Get API information from root endpoint"""
    try:
        response = requests.get(f"{API_BASE_URL}/", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Error connecting to API: {str(e)}")
        return None

def check_api_health():
    """Check API health status"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return None

def get_person_ids_from_api():
    """Get all person IDs from API"""
    try:
        response = requests.get(f"{API_BASE_URL}/person_ids", timeout=10)
        response.raise_for_status()
        data = response.json()
        return data.get("person_ids", [])
    except Exception as e:
        logger.error(f"Error getting person IDs: {str(e)}")
        return []

def get_profile_from_api(person_id):
    """Get user profile from API"""
    try:
        response = requests.get(f"{API_BASE_URL}/profile/{person_id}", timeout=10)
        response.raise_for_status()
        data = response.json()
        return data.get("profile", None)
    except Exception as e:
        logger.error(f"Error getting profile: {str(e)}")
        return None

def ask_health_question_api(query, person_id):
    """Send health question to API"""
    try:
        payload = {
            "query": query,
            "person_id": person_id
        }
        response = requests.post(f"{API_BASE_URL}/ask", json=payload, timeout=120)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Error asking question: {str(e)}")
        return {"error": str(e)}

# Page configuration
st.set_page_config(
    page_title="Personalized Health Coach",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.title("Personalized Health Coach")
st.markdown("""
Welcome to your AI powered health coach!\n
This system provides personalized health recommendations
based on your profile and medical knowledge from trusted sources.
""")

# API Status Display
api_col1, api_col2 = st.columns([2, 1])

with api_col1:
    # Get API info
    api_info = get_api_info()
    if api_info:
        st.success(f"✅ Connected to API: {api_info.get('message', 'Unknown')}")

        # Show endpoints in an expander
        with st.expander("📡 Available API Endpoints", expanded=False):
            endpoints = api_info.get('endpoints', {})
            for endpoint, description in endpoints.items():
                st.markdown(f"**{endpoint}**: {description}")
    else:
        st.error(f"❌ Cannot connect to API at {API_BASE_URL}. Please ensure the API server is running.")
        st.info("Start the API with: `python run_api.py`")

with api_col2:
    # Health check
    health = check_api_health()
    if health and health.get('status') == 'healthy':
        st.metric(
            label="API Status",
            value=health.get('status', 'unknown').upper(),
            delta=f"{health.get('total_users', 0)} users"
        )
    else:
        st.metric(label="API Status", value="OFFLINE")

st.divider()

# Sidebar for user selection
st.sidebar.header("User Selection")

try:
    # Get available person IDs from API
    person_ids = get_person_ids_from_api()

    if not person_ids:
        st.sidebar.error("No users found in database. Please run data_ingestion.py first.")
        st.stop()
    
    # Person ID selector
    selected_person_id = st.sidebar.selectbox(
        "Select Person ID",
        options=person_ids,
        help="Choose a person ID to load their health profile"
    )
    
    # Load and display user profile
    if selected_person_id:
        user_profile = get_profile_from_api(selected_person_id)

        if user_profile:
            st.sidebar.success(f"Profile loaded for Person ID: {selected_person_id}")
            
            # Display profile in sidebar
            st.sidebar.subheader("Current Profile")
            
            # Create profile display
            profile_data = {
                "Age": user_profile.get('age', 'N/A'),
                "Gender": user_profile.get('gender', 'N/A'),
                "Occupation": user_profile.get('occupation', 'N/A'),
                "Sleep Duration": f"{user_profile.get('sleep_duration', 'N/A')} hrs",
                "Sleep Quality": f"{user_profile.get('quality_of_sleep', 'N/A')}/10",
                "Activity Level": user_profile.get('physical_activity_level', 'N/A'),
                "Stress Level": f"{user_profile.get('stress_level', 'N/A')}/10",
                "Heart Rate": f"{user_profile.get('heart_rate', 'N/A')} bpm",
                "Daily Steps": user_profile.get('daily_steps', 'N/A'),
                "BMI Category": user_profile.get('bmi_category', 'N/A'),
                "Sleep Disorder": user_profile.get('sleep_disorder', 'None')
            }
            
            for key, value in profile_data.items():
                st.sidebar.text(f"{key}: {value}")
        else:
            st.sidebar.error("Could not load profile")

except Exception as e:
    st.sidebar.error(f"Error loading user data: {str(e)}")
    logger.error(f"Sidebar error: {str(e)}")

# Main content area
st.header("Ask Your Health Question")

# Query input
user_query = st.text_area(
    "What would you like to know about your health?",
    height=100,
    placeholder="Example: How can I improve my sleep quality? What exercise is best for me? How can I reduce my stress?",
    help="Ask any health-related question and get personalized recommendations"
)

# Options
col1, col2 = st.columns(2)

with col1:
    show_reasoning = st.checkbox(
        "Show detailed reasoning",
        value=False,
        help="Display the agent's reasoning process (analyzer, retriever, recommender)"
    )

with col2:
    # Submit button
    submit_button = st.button("Get Recommendations", type="primary", use_container_width=True)

# Process query
if submit_button:
    if not user_query.strip():
        st.warning("Please enter a health question.")
    else:
        try:
            # Show loading spinner
            with st.spinner("Analyzing your profile and generating recommendations..."):
                # Call API to get recommendations
                result = ask_health_question_api(user_query, selected_person_id)

            # Check for errors
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                # Display results
                st.success("Analysis complete!")
                
                # Main response
                st.subheader("Your Personalized Recommendations")
                st.markdown(result.get("final_response", "No recommendations generated."))
                
                # Show reasoning if requested
                if show_reasoning:
                    st.divider()
                    st.subheader("Detailed Reasoning Process")
                    
                    # Analyzer reasoning
                    with st.expander("Step 1: Analysis", expanded=True):
                        st.markdown("**Analyzer Agent Reasoning:**")
                        st.text(result.get("analyzer_reasoning", "No reasoning available."))
                    
                    # Retriever reasoning
                    with st.expander("Step 2: Knowledge Retrieval", expanded=False):
                        st.markdown("**Retriever Agent Reasoning:**")
                        st.text(result.get("retriever_reasoning", "No reasoning available."))
                    
                    # Recommender reasoning
                    with st.expander("Step 3: Recommendation Generation", expanded=False):
                        st.markdown("**Recommender Agent Reasoning:**")
                        st.text(result.get("recommender_reasoning", "No reasoning available."))
        
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            logger.error(f"Streamlit query error: {str(e)}")

# Footer with information
st.divider()

# Information tabs
tab1, tab2, tab3 = st.tabs(["About", "How It Works", "Data Sources"])

with tab1:
    st.markdown("""
    ### About This Application
    
    This is a **Personalized Digital Health Coach** powered by AI. It uses:
    - **LangGraph ReAct Agents** for multi-step reasoning
    - **RAG (Retrieval-Augmented Generation)** with medical knowledge
    - **Health Ontology** for understanding relationships between health factors
    - **Groq LLaMA 3.1** for fast, efficient language processing
    
    The system provides evidence-based recommendations tailored to your unique health profile.
    """)

with tab2:
    st.markdown("""
    ### How It Works
    
    The agent workflow consists of three steps:
    
    1. **Analyzer Agent** 
       - Analyzes your query and health profile
       - Identifies key health entities and concerns
       - Uses ReAct reasoning to plan next steps
    
    2. **Retriever Agent** 
       - Searches medical knowledge base (Mayo Clinic, NIH, CDC, WHO, etc.)
       - Queries health ontology for relationships
       - Retrieves relevant information to answer your query
    
    3. **Recommender Agent** 
       - Synthesizes all information
       - Generates personalized, actionable recommendations
       - Adds medical disclaimer for safety
    
    All outputs include a medical disclaimer reminding you to consult healthcare professionals.
    """)

with tab3:
    st.markdown("""
    ### Data Sources
    
    **User Health Data:**
    - Sleep Health and Lifestyle Dataset from Kaggle
    - Includes sleep duration, activity levels, stress, heart rate, etc.
    
    **Medical Knowledge Base:**
    - Mayo Clinic (Exercise, Sleep, Nutrition, Stress, Hydration, Heart Health)
    - National Institutes of Health (NIH) - Physical Activity & Dietary Guidelines
    - Centers for Disease Control (CDC) - Hydration Guidelines
    - World Health Organization (WHO) - Healthy Diet
    - Harvard Health - Walking Benefits
    - American Heart Association - Daily Steps Guidelines
    
    **Health Ontology:**
    - Custom-built graph with 25+ health entities
    - 40+ relationships between factors (sleep→energy, exercise→stress, etc.)
    """)

# Sidebar footer
st.sidebar.divider()
st.sidebar.markdown("""
    **Version:** 1.0.0  
    **Model:** Groq LLaMA 3.1 8B  
    **Embeddings:** all-MiniLM-L6-v2  
    **Vector Store:** FAISS (CPU)
    **Developed by:** COBSCDS242P-020
""")

# Run instructions at the bottom
if __name__ == "__main__":
    pass  # Streamlit handles the main loop