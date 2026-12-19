"""
Model Context Protocol (MCP) Server
30-Day Hospital Readmission Predictive & Assistant System

Defines the three clinical tools and their in-process dispatcher. The same functions are served over the
real MCP protocol by src/mcp_sdk_server.py (official MCP Python SDK, stdio). Tools:
1. `get_patient_readmission_risk`: Tabular ML risk probability and top 3 SHAP factor explanations.
2. `query_clinical_notes`: Metadata-filtered semantic search over patient discharge summaries.
3. `get_guidelines`: Knowledge base search for evidence-based transition guidelines.

Access paths:
- In-process calls (default for the agent and the dashboard).
- Official MCP server (src/mcp_sdk_server.py) used by the agent when USE_MCP=1.
- A small optional HTTP wrapper (FastAPI) for manual tests.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    from pydantic import BaseModel, Field
    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False
    BaseModel = object
    Field = lambda *args, **kwargs: None

from src.ml_model import ReadmissionPredictor
from src.rag_pipeline import ClinicalRAGPipeline

# Initialize shared singletons
predictor = ReadmissionPredictor()
rag_pipeline = ClinicalRAGPipeline()

# Ensure model and vector stores are ready
def initialize_services():
    predictor.load_saved_model()

# ==========================================
# Tool Implementations
# ==========================================

def get_patient_readmission_risk(patient_id: str) -> Dict[str, Any]:
    """
    Fetches the 30-day hospital readmission risk prediction and top 3 SHAP feature explanations.
    
    Args:
        patient_id: The unique patient identifier (e.g., 'P1001').
    Returns:
        Dictionary containing risk score, risk level, and top 3 SHAP drivers with clinical interpretations.
    """
    try:
        result = predictor.predict_patient(patient_id)
        return {
            "status": "success",
            "patient_id": patient_id,
            "readmission_risk_score": result["readmission_risk_score"],
            "risk_percentage": result["risk_percentage"],
            "risk_level": result["risk_level"],
            "top_3_shap_factors": result["top_3_shap_factors"],
            "clinical_summary": result["clinical_summary"]
        }
    except Exception as e:
        return {
            "status": "error",
            "patient_id": patient_id,
            "message": f"Failed to retrieve risk for patient {patient_id}: {str(e)}"
        }

def query_clinical_notes(patient_id: str, query: str, top_k: int = 3) -> Dict[str, Any]:
    """
    Performs metadata-filtered vector search over the patient's EHR discharge notes and clinical history.
    
    Args:
        patient_id: The unique patient identifier (e.g., 'P1001').
        query: Clinical question or key search phrase.
        top_k: Number of relevant semantic chunks to return (default 3).
    Returns:
        List of matching note excerpts with section headers and relevance scores.
    """
    try:
        chunks = rag_pipeline.query_clinical_notes(patient_id, query, top_k=top_k)
        formatted_chunks = []
        for c in chunks:
            formatted_chunks.append({
                "section": c["metadata"].get("section", "General Note"),
                "text": c["text"],
                "similarity_score": c["similarity_score"]
            })
        return {
            "status": "success",
            "patient_id": patient_id,
            "query": query,
            "retrieved_count": len(formatted_chunks),
            "passages": formatted_chunks
        }
    except Exception as e:
        return {
            "status": "error",
            "patient_id": patient_id,
            "message": f"Failed to query notes for patient {patient_id}: {str(e)}"
        }

def get_guidelines(topic: str, top_k: int = 2) -> Dict[str, Any]:
    """
    RAG lookup for evidence-based clinical follow-up guidelines (e.g., Heart Failure, Diabetes, COPD, Polypharmacy).
    
    Args:
        topic: Medical condition or post-discharge protocol topic.
        top_k: Number of guideline excerpts to return.
    Returns:
        List of matching guideline recommendations and follow-up protocols.
    """
    try:
        chunks = rag_pipeline.query_guidelines(topic, top_k=top_k)
        formatted = []
        for c in chunks:
            formatted.append({
                "guideline_topic": c["metadata"].get("doc_id", topic),
                "text": c["text"],
                "similarity_score": c["similarity_score"]
            })
        return {
            "status": "success",
            "topic": topic,
            "guideline_excerpts": formatted
        }
    except Exception as e:
        return {
            "status": "error",
            "topic": topic,
            "message": f"Failed to retrieve guidelines: {str(e)}"
        }

# ==========================================
# MCP Tool Metadata Registry (JSON Schema)
# ==========================================

MCP_TOOLS = [
    {
        "name": "get_patient_readmission_risk",
        "description": "Calculates 30-day hospital readmission risk score using XGBoost and extracts top 3 patient-specific SHAP feature attributions.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_id": {
                    "type": "string",
                    "description": "The unique patient identifier (e.g., 'P1001')"
                }
            },
            "required": ["patient_id"]
        }
    },
    {
        "name": "query_clinical_notes",
        "description": "Searches unstructured EHR discharge summaries, hospital course, discharge medications, and lab trends for a specific patient using vector similarity.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_id": {
                    "type": "string",
                    "description": "The unique patient identifier (e.g., 'P1001')"
                },
                "query": {
                    "type": "string",
                    "description": "Clinical question or keywords (e.g., 'discharge creatinine trends', 'active prescriptions')"
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of relevant sections to retrieve (default: 3)"
                }
            },
            "required": ["patient_id", "query"]
        }
    },
    {
        "name": "get_guidelines",
        "description": "Retrieves evidence-based post-discharge clinical practice guidelines and protocols (e.g., Heart Failure GDMT, Diabetes insulin discharge, COPD, Polypharmacy).",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "Medical condition or transition protocol topic"
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of guideline passages to retrieve (default: 2)"
                }
            },
            "required": ["topic"]
        }
    }
]

# Mapping for direct dispatch
TOOL_DISPATCH = {
    "get_patient_readmission_risk": get_patient_readmission_risk,
    "query_clinical_notes": query_clinical_notes,
    "get_guidelines": get_guidelines
}

def execute_tool(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Universal dispatcher for MCP tools."""
    if tool_name not in TOOL_DISPATCH:
        return {"status": "error", "message": f"Unknown tool '{tool_name}'"}
    fn = TOOL_DISPATCH[tool_name]
    return fn(**arguments)

# ==========================================
# Optional FastAPI Server for HTTP / SSE MCP
# ==========================================
try:
    from fastapi import FastAPI
    app = FastAPI(
        title="Hospital Readmission MCP Server",
        description="Model Context Protocol Server for 30-Day Readmission Risk & Clinical RAG",
        version="1.0.0"
    )

    class ToolCallRequest(BaseModel):
        tool: str
        arguments: Dict[str, Any]

    @app.get("/tools")
    def list_tools():
        return {"tools": MCP_TOOLS}

    @app.post("/call")
    def call_tool_endpoint(req: ToolCallRequest):
        return execute_tool(req.tool, req.arguments)

except ImportError:
    app = None

if __name__ == "__main__":
    initialize_services()
    print("MCP Server initialized with tools:")
    for t in MCP_TOOLS:
        print(f" - {t['name']}: {t['description']}")
    
    print("\nTesting 'get_patient_readmission_risk' for P1001:")
    res = execute_tool("get_patient_readmission_risk", {"patient_id": "P1001"})
    print(json.dumps(res, indent=2))
