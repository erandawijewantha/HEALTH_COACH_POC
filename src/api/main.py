# main.py
# FastAPI server for health coach API endpoints

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
import uvicorn
from src.agents.workflow import run_health_coach_agent
from src.core.database import get_user_profile, get_all_person_ids
from src.utils.helpers import logger

# Initialize FastAPI app
app = FastAPI(
    title="Personalized Health Coach API",
    description="AI-powered health coaching system with ReAct agents",
    version="1.0.0"
)

# Request models
class HealthQuery(BaseModel):
    """Request model for health queries"""
    query: str
    person_id: int

class ProfileRequest(BaseModel):
    """Request model for profile lookup"""
    person_id: int

# Response models
class HealthResponse(BaseModel):
    """Response model for health recommendations"""
    final_response: str
    recommendations: str
    person_id: int
    analyzer_reasoning: Optional[str] = None
    retriever_reasoning: Optional[str] = None
    recommender_reasoning: Optional[str] = None
    error: Optional[str] = None

@app.get("/")
def read_root():
    """
    Root endpoint - health check and API info.
    """
    return {
        "message": "Personalized Health Coach API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "POST /ask": "Get personalized health recommendations",
            "GET /profile/{person_id}": "Get user profile",
            "GET /person_ids": "Get list of all person IDs",
            "GET /health": "Health check"
        }
    }

@app.get("/health")
def health_check():
    """
    Health check endpoint.
    """
    try:
        # Check if database is accessible
        person_ids = get_all_person_ids()

        return {
            "status": "healthy",
            "database": "connected",
            "total_users": len(person_ids)
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }

@app.post("/ask", response_model=HealthResponse)
def ask_health_question(request: HealthQuery):
    """
    Main endpoint for health queries.
    Runs the full agent workflow and returns personalized recommendations.

    Args:
        request: HealthQuery with query text and person_id

    Returns:
        HealthResponse with recommendations and reasoning traces
    """
    try:
        logger.info(f"Received query from person_id {request.person_id}: {request.query}")

        # Validate inputs
        if not request.query or len(request.query.strip()) == 0:
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        if request.person_id <= 0:
            raise HTTPException(status_code=400, detail="Invalid person_id")

        # Run agent workflow
        result = run_health_coach_agent(request.query, request.person_id)

        # Check for errors
        if "error" in result and result["error"]:
            logger.error(f"Agent workflow error: {result['error']}")
            raise HTTPException(status_code=500, detail=result["error"])

        # Return response
        return HealthResponse(
            final_response=result.get("final_response", ""),
            recommendations=result.get("recommendations", ""),
            person_id=result.get("person_id", request.person_id),
            analyzer_reasoning=result.get("analyzer_reasoning", ""),
            retriever_reasoning=result.get("retriever_reasoning", ""),
            recommender_reasoning=result.get("recommender_reasoning", "")
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/profile/{person_id}")
def get_profile(person_id: int):
    """
    Get user profile by person_id.

    Args:
        person_id: user's person ID

    Returns:
        user profile dictionary
    """
    try:
        logger.info(f"Profile request for person_id {person_id}")

        if person_id <= 0:
            raise HTTPException(status_code=400, detail="Invalid person_id")

        # Get profile from database
        profile = get_user_profile(person_id)

        if profile is None:
            raise HTTPException(status_code=404, detail=f"Profile not found for person_id {person_id}")

        return {
            "person_id": person_id,
            "profile": profile
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting profile: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/person_ids")
def list_person_ids():
    """
    Get list of all available person IDs in database.

    Returns:
        list of person IDs
    """
    try:
        logger.info("Listing all person IDs")

        person_ids = get_all_person_ids()

        return {
            "total_users": len(person_ids),
            "person_ids": person_ids
        }

    except Exception as e:
        logger.error(f"Error listing person IDs: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/profile")
def lookup_profile(request: ProfileRequest):
    """
    Alternative endpoint to get profile using POST.

    Args:
        request: ProfileRequest with person_id

    Returns:
        user profile dictionary
    """
    return get_profile(request.person_id)

# Custom exception handler
@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    """
    Global exception handler for unhandled errors.
    """
    logger.error(f"Unhandled exception: {str(exc)}")
    return {
        "error": "Internal server error",
        "detail": str(exc)
    }

if __name__ == "__main__":
    # Run the FastAPI server
    logger.info("Starting FastAPI server...")
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
