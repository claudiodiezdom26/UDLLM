"""
Checks the real MCP server end to end.

1. Starts src/mcp_sdk_server.py as a subprocess (official MCP SDK, stdio transport).
2. Lists the tools it advertises and calls each one through the MCP protocol.
3. Runs the agent with its tool calls routed through that server.

Run `python run_demo.py` once first, so the model and the vector index exist.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["USE_MCP"] = "1"

from src.mcp_client import MCPToolClient
from src.agent import ClinicalReadmissionAgent


def main():
    client = MCPToolClient()
    try:
        print("Tools advertised by the MCP server:")
        for t in client.list_tools():
            print(f" - {t['name']}")
        r = client.call_tool("get_patient_readmission_risk", {"patient_id": "P1001"})
        print("\nget_patient_readmission_risk(P1001):", r["risk_percentage"], r["risk_level"])
        n = client.call_tool("query_clinical_notes", {"patient_id": "P1001", "query": "discharge medications", "top_k": 2})
        print("query_clinical_notes: sections =", [p["section"] for p in n["passages"]])
        g = client.call_tool("get_guidelines", {"topic": "heart failure", "top_k": 1})
        print("get_guidelines: topics =", [e["guideline_topic"] for e in g["guideline_excerpts"]])
    finally:
        client.close()

    print("\nAgent with tool calls routed through MCP:")
    agent = ClinicalReadmissionAgent()
    print("  MCP in use:", agent.mcp_client is not None)
    state = agent.execute_workflow("Order home health nursing and adjust insulin dosage.", "P1001")
    print("  tools:", list(state["tool_outputs"]))
    print("  approval status:", state["approval_status"])


if __name__ == "__main__":
    main()
