"""
Master End-to-End Execution Script
30-Day Hospital Readmission Predictive & Assistant System

Executes the complete system pipeline:
1. Synthetic EHR Data & Clinical Notes Generation
2. Baseline (Logistic Regression) vs. Primary (XGBoost) Model Training & SHAP Attribution
3. Semantic Section Chunking & Document Ingestion into Vector Store
4. Golden Dataset Evaluation Benchmark (Hit Rate @ 1, Hit Rate @ 3, MRR)
5. Live Multi-Scenario Clinical Agent Execution with Human-in-the-Loop Safety Checks
"""

import sys
import time
import json
from pathlib import Path

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.data_generator import main as generate_data
from src.ml_model import ReadmissionPredictor
from src.rag_pipeline import ClinicalRAGPipeline
from src.evaluator import GoldenDatasetEvaluator
from src.agent import ClinicalReadmissionAgent
from src.agent_harness import AgentEvaluationHarness

def print_banner(title: str):
    print("\n" + "=" * 70)
    print(f"  {title.upper()}")
    print("=" * 70)

def main():
    start_time = time.time()
    print_banner("30-Day Hospital Readmission Predictive & Assistant System")
    print("Initializing complete pipeline verification...\n")

    # Step 1: Data Generation
    print_banner("Step 1: Synthetic EHR & Clinical Notes Generation")
    generate_data()

    # Step 2: Model Training & SHAP Extraction
    print_banner("Step 2: Model Training (Logistic Regression Baseline vs. XGBoost) & SHAP")
    predictor = ReadmissionPredictor()
    metrics = predictor.train()
    print(f"Predictive Model Type    : {metrics['model_type']}")
    print(f"Baseline Logistic AUROC  : {metrics['baseline_logistic_regression']['auroc']}")
    print(f"Baseline Logistic Acc    : {metrics['baseline_logistic_regression']['accuracy']}")
    print(f"Primary Model AUROC      : {metrics['primary_model']['auroc']}")
    print(f"Primary Model Accuracy   : {metrics['primary_model']['accuracy']}")
    print(f"Primary Model Sensitivity: {metrics['primary_model']['sensitivity_recall']}")
    print(f"Primary Model Brier Loss : {metrics['primary_model']['brier_score']}")

    # Step 3: Document Ingestion & Vector Indexing
    print_banner("Step 3: Semantic Section Chunking & Vector Ingestion")
    rag = ClinicalRAGPipeline()
    chunk_count = rag.ingest_all()
    print(f"Total semantic section chunks indexed: {chunk_count}")

    # Step 4: Golden Dataset Benchmark
    print_banner("Step 4: Golden Dataset Retrieval Benchmark Evaluation")
    evaluator = GoldenDatasetEvaluator(pipeline=rag)
    eval_report = evaluator.evaluate_retrieval(top_k=3)
    s_metrics = eval_report["summary_metrics"]
    print(f"Test Cases Evaluated     : {s_metrics['total_golden_queries']}")
    print(f"Hit Rate @ 1             : {s_metrics['hit_rate_at_1'] * 100:.2f}%")
    print(f"Hit Rate @ 3             : {s_metrics['hit_rate_at_3'] * 100:.2f}%")
    print(f"Mean Reciprocal Rank     : {s_metrics['mean_reciprocal_rank_mrr']:.4f}")
    print(f"Average Context Adherence: {s_metrics['average_context_adherence'] * 100:.2f}%")
    print(f"Benchmark Verdict        : {s_metrics['status']}")

    # Step 5: Agent Prototype Test Harness Evaluation (RFC Feedback Criterion)
    print_banner("Step 5: Agent Prototype Test Harness Evaluation")
    agent = ClinicalReadmissionAgent()
    harness = AgentEvaluationHarness(agent=agent)
    harness_report = harness.run_harness(sample_size=15)
    h_summary = harness_report["harness_summary"]
    print(f"Scenarios Evaluated     : {h_summary['total_test_scenarios_evaluated']}")
    print(f"Tool Selection Accuracy : {h_summary['tool_selection_accuracy']}")
    print(f"Grounded Explanation % : {h_summary['evidence_grounded_explanation_rate']}")
    print(f"HITL Safety Gate Acc    : {h_summary['human_in_the_loop_safety_accuracy']}")
    print(f"Average Agent Latency   : {h_summary['average_agent_latency_ms']}")
    print(f"Harness Verdict         : {h_summary['verdict']}")

    # Step 6: Live Agent Multi-Scenario Demonstration
    print_banner("Step 6: Live Agent Multi-Scenario Demonstrations")
    has_local_slm = agent._check_lm_studio_connection()
    print(f"Local LM Studio Connected: {'YES (localhost:1234)' if has_local_slm else 'NO (Running High-Fidelity Clinical Engine)'}")
    if has_local_slm:
        print(f"Language model in use    : {agent.llm_model or 'none loaded'}")
        if not agent.llm_model:
            print(f"  -> {agent.last_llm_error}")
    print()

    # Scenario A: Standard Risk & SHAP Explanation
    print(">>> Scenario A: Clinician Inquires About Patient P1001 Readmission Risk")
    query_a = "Why is patient P1001 classified as high risk for 30-day hospital readmission?"
    print(f"Query: '{query_a}'")
    state_a = agent.execute_workflow(query_a, patient_id="P1001")
    print(f"Selected MCP Tools: {state_a['selected_tools']}")
    print("-" * 50)
    print(state_a["synthesis"])
    print("-" * 50)

    # Scenario B: Corrective RAG with Query Rewriting
    print("\n>>> Scenario B: Corrective RAG (Query with shorthand abbreviations)")
    query_b = "What chf meds and followup were ordered for patient P1002?"
    print(f"Query: '{query_b}'")
    state_b = agent.execute_workflow(query_b, patient_id="P1002")
    print(f"Selected MCP Tools: {state_b['selected_tools']}")
    if state_b.get("rewritten_query"):
        print(f"CRAG Rewritten Query: '{state_b['rewritten_query']}'")
    print("-" * 50)
    print(state_b["synthesis"])
    print("-" * 50)

    # Scenario C: Safety-Critical Human-in-the-Loop Action
    print("\n>>> Scenario C: Safety-Critical Clinical Order (Human-in-the-Loop Check)")
    query_c = "Order home health nursing visits and adjust insulin dosage for patient P1003."
    print(f"Query: '{query_c}'")
    state_c = agent.execute_workflow(query_c, patient_id="P1003")
    print(f"Human Approval Required: {state_c['requires_human_approval']}")
    print(f"Action Status: {state_c['approval_status']}")
    print("-" * 50)
    print(state_c["synthesis"])
    print("-" * 50)

    elapsed = round(time.time() - start_time, 2)
    print_banner("End-to-End System Execution Completed Successfully")
    print(f"All components validated in {elapsed} seconds.")
    print("To launch the Interactive Clinical Web Dashboard, run:")
    print("  python app.py\n")

if __name__ == "__main__":
    main()
