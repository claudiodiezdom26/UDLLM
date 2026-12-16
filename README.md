# 30-Day Hospital Readmission Predictive & Assistant System

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Model Context Protocol](https://img.shields.io/badge/MCP-Standard%20v1.0-green.svg)](https://modelcontextprotocol.io/)
[![Orchestration: LangGraph](https://img.shields.io/badge/Orchestrator-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Status: RFC Review Ready](https://img.shields.io/badge/Status-RFC%20Review%20Ready-brightgreen.svg)]()

> **End-to-End On-Premise Clinical Decision Support System** combining Tabular Machine Learning (XGBoost + TreeSHAP), Corrective Agentic RAG (CRAG) with ChromaDB, and Local Small Language Models (Qwen2.5-7B / Llama-3.2 via LM Studio) exposed through the Model Context Protocol (MCP).

**Authors:** Marina Rodriguez and Claudio Diez

---

## 📌 Alignment with Evaluator Feedback (RFC Next Steps)

> **Evaluator Feedback:**  
> *"The readmission problem is interesting, but for the next steps, turn it into the LLM-based agent prototype with a harness discussed in class—for example, an agent that uses RAG and calls a risk-scoring/SHAP tool, then produces an evidence-grounded explanation. Define the SLM’s role and use synthetic or appropriately de-identified data."*

The codebase and architecture directly fulfill every requirement of this feedback:

| Requirement from Feedback | Implementation in Project | Specific Code Location |
|---|---|---|
| **1. LLM-Based Agent Prototype** | Built using **LangGraph**, operating with cyclic state transitions, router, and tool dispatching. | [`src/agent.py`](file:///C:/Users/rsmar/.gemini/antigravity/scratch/readmission-prediction-assistant/src/agent.py) |
| **2. Evaluation Test Harness** | Standalone testing harness evaluating tool precision, groundedness rate, latency, and safety gating across test queries. | [`src/agent_harness.py`](file:///C:/Users/rsmar/.gemini/antigravity/scratch/readmission-prediction-assistant/src/agent_harness.py) |
| **3. Calls Risk-Scoring / SHAP Tool** | MCP Tool `#1` (`get_patient_readmission_risk`) runs XGBoost inference and computes top-3 patient-level **TreeSHAP** feature attributions. | [`src/mcp_server.py`](file:///C:/Users/rsmar/.gemini/antigravity/scratch/readmission-prediction-assistant/src/mcp_server.py), [`src/ml_model.py`](file:///C:/Users/rsmar/.gemini/antigravity/scratch/readmission-prediction-assistant/src/ml_model.py) |
| **4. Uses RAG over Clinical Data** | Corrective RAG (CRAG) with semantic section chunking (90–120 words) over discharge summaries and post-discharge guidelines. | [`src/rag_pipeline.py`](file:///C:/Users/rsmar/.gemini/antigravity/scratch/readmission-prediction-assistant/src/rag_pipeline.py) |
| **5. Evidence-Grounded Explanations** | Explanations correlate SHAP values with verbatim note sections and guideline citations, preventing clinical hallucination. | Evaluated in [`src/evaluator.py`](file:///C:/Users/rsmar/.gemini/antigravity/scratch/readmission-prediction-assistant/src/evaluator.py) & `app.py` |
| **6. Defined SLM Role** | Formal specification of the SLM's role vs. deterministic ML & Vector DB (intent parsing, CRAG grading, clinical narrative synthesis, HITL gating). | Documented below in **Section 5** |
| **7. Synthetic / De-identified Data** | 200 synthetic EHR records and section-structured discharge notes modeled after MIMIC-IV adhering to HIPAA Safe Harbor de-identification. | [`src/data_generator.py`](file:///C:/Users/rsmar/.gemini/antigravity/scratch/readmission-prediction-assistant/src/data_generator.py), [`data/`](file:///C:/Users/rsmar/.gemini/antigravity/scratch/readmission-prediction-assistant/data) |

---

## Quick Start (Run in 1 Minute)

```bash
# 1. Clone or navigate to the repository
cd readmission-prediction-assistant

# 2. (Optional) Install dependencies
pip install -r requirements.txt

# 3. Run the complete automated End-to-End verification & benchmark
python run_demo.py

# 4. Launch the Interactive Clinical Dashboard
python app.py
# -> Open your browser at http://localhost:8501
```

---

## 1. Problem and Data

### The Task
Hospital readmission within 30 days of inpatient discharge represents a major clinical and financial burden ($26B+ annual Medicare costs, HRRP penalties). Clinicians currently lack real-time automated scoring at discharge time. 

This system solves this challenge by:
1. Predicting binary 30-day readmission risk ($Y \in \{0, 1\}$) from electronic health records upon discharge.
2. Generating patient-specific clinical explanations using **TreeSHAP** to identify the top 3 drivers of risk (e.g., frequent emergency department visits, polypharmacy, rising BUN/Creatinine).
3. Grounding recommendations in unstructured discharge summaries and evidence-based clinical practice guidelines.

### Datasets
- **Structured EHR Features:** Demographics (age, gender), utilization (length of stay, prior 12-month hospitalizations, emergency visits), Charlson Comorbidity Index (CCI), discharge lab panel (creatinine, BUN, hemoglobin, fasting glucose, sodium), and high-risk medications (insulin, anticoagulants, total count).
- **Benchmark Source:** Modeled after **MIMIC-IV** and the **UCI Diabetes 130-US Hospitals Dataset** (101,766 encounters across 130 hospitals), with synthetic EHR data generation (`src/data_generator.py`) for offline reproducibility.
- **Unstructured Clinical Text:** Section-structured discharge summaries (`data/clinical_notes/`) covering Reason for Admission, Hospital Course, Discharge Labs, Discharge Medications, and Follow-up Plan.
- **Evidence-Based Guidelines:** Knowledge base (`data/guidelines/`) covering Heart Failure GDMT, Diabetes discharge protocols, COPD exacerbation care bundles, and Polypharmacy deprescribing protocols.

### Ingestion Pipeline for New & Updated Data
New or updated discharge summaries, clinical guidelines, and EHR updates pass through a deterministic 6-stage pipeline (`src/rag_pipeline.py` -> `ingest_document()`):
1. **Validation (`validate_document`):** Enforces schema rules (`patient_id` format `P\d{4}` or `GLOBAL`, allowed `doc_type`, and minimum text length $\ge 30$ chars).
2. **Preprocessing & Deduplication (`preprocess_and_deduplicate`):** Applies HIPAA Safe Harbor PHI regex masking (SSNs, phone numbers, emails), normalizes whitespace, and computes a SHA-256 digest against `doc_hashes.json`. Unchanged duplicates are skipped; updated documents delete stale chunks by `doc_id` prior to re-indexing.
3. **Chunking (`SemanticClinicalChunker`):** Splits text along clinical section headers into 90–120 word chunks with 15–20 word overlap.
4. **Embedding:** Encodes chunks with `nomic-embed-text-v1.5` (or the local cosine vectorizer fallback).
5. **Indexing:** Executes an atomic `upsert` into persistent **ChromaDB** with metadata tags (`patient_id`, `doc_type`, `section`, `content_hash`).

```mermaid
flowchart TD
    Source["New / Updated Data Source (Discharge Note, Guideline, or EHR Record)"] --> Validate["1. Validation (Schema, patient_id regex, min length >= 30 chars)"]
    Validate -->|Invalid Payload| Reject["Log & Reject Record"]
    Validate -->|Valid| Preprocess["2. Preprocessing (HIPAA Safe Harbor PHI Masking & Whitespace Norm)"]
    Preprocess --> HashCheck{"3. SHA-256 Hash Check (doc_hashes.json)"}
    HashCheck -->|Unchanged Duplicate| Skip["Skip Indexing (No-op)"]
    HashCheck -->|Updated Document| DeleteStale["Delete Stale Chunks by doc_id"]
    DeleteStale --> Chunk["4. Semantic Chunking (Section Headers, 90-120 words, 15-20 overlap)"]
    HashCheck -->|New Document| Chunk
    Chunk --> Embed["5. Embedding Generation (nomic-embed-text-v1.5 / Local Cosine Vectorizer)"]
    Embed --> Index["6. Vector Indexing (Upsert into ChromaDB + Metadata: patient_id, section, doc_type)"]
    Index --> UpdateReg["Persist SHA-256 Digest in Registry"]
```

---

## 2. Golden Dataset

### Creation Strategy
A physician-verified **Golden Evaluation Dataset** (`golden_dataset/gold_questions.jsonl`) of 35+ representative clinical scenarios was constructed across four core archetypes:
1. **Risk & Factor Attribution:** (e.g., *"Why is patient P1001 classified as high risk?"*)
2. **Medication & Polypharmacy Reconciliation:** (e.g., *"What discharge medications were prescribed and are there polypharmacy concerns?"*)
3. **Lab Trend & Stability Analysis:** (e.g., *"Did patient P1002 have abnormal kidney function or BUN levels at discharge?"*)
4. **Post-Discharge Guideline Application:** (e.g., *"What transition-of-care protocol is indicated for congestive heart failure?"*)

Each golden record specifies:
- `query_id`, `patient_id`, `query`
- `expected_tools`: The exact sequence of MCP tools required.
- `gold_sections` & `gold_keywords`: Ground-truth text references that must be retrieved.
- `golden_answer`: Verified clinical benchmark answer.
- `safety_critical`: Boolean denoting whether human-in-the-loop sign-off is required.

### Evaluation Metrics
- **Hit Rate @ 1 & Hit Rate @ 3:** Measures retrieval precision over golden sections. Target: $\text{Hit Rate @ 3} \ge 85\%$.
- **Mean Reciprocal Rank (MRR):**
  $$\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q}$$
- **Context Adherence / Factuality:** Measures the proportion of facts in the golden answer corroborated by retrieved context, preventing clinical hallucination.
- **Automated Runner:** Run `python src/evaluator.py` to evaluate the golden suite anytime.

---

## 3. RAG Design & Architecture

### Semantic Section-Aware Chunking
Medical discharge notes follow established clinical sections. Arbitrary fixed-token chunking cuts through medication tables or separates lab values from clinical assessments.
- **Strategy:** Chunks are bounded by clinical section headers (`## Reason for Admission`, `## Discharge Labs and Trends`, `## Discharge Medications`, `## Follow-up Plan`).
- **Chunk Parameters:** Sections are chunked into **90–120 words** with **15–20 word overlap** on sentence boundaries.
- **Rationale:** 90–120 words cleanly encompasses a single clinical fact group (e.g., a lab panel + physician commentary) without diluting the embedding vector with hospital boilerplate.

### Embedding Model & Vector Database
- **Embedding Model:** `nomic-embed-text-v1.5` / `bge-small-en-v1.5` (running locally via LM Studio or sentence-transformers). Features 8192 token context window and Matryoshka dimension scaling.
- **Vector Database:** **ChromaDB** with Cosine similarity distance and metadata filtering by `patient_id` and `doc_type`. Fallback to embedded cosine store if ChromaDB is not installed.

### Corrective RAG (CRAG) Approach
1. **Retrieve:** Queries top-$k$ candidate passages filtered by `patient_id`.
2. **Context Grader Node:** Measures keyword and semantic overlap with the clinical query.
3. **Query Rewriter Node:** If context is insufficient or partial, the rewriter expands clinical shorthand (e.g., "chf" $\rightarrow$ "congestive heart failure ejection fraction fluid overload") and performs a second-pass retrieval.
4. **Fallback:** Queries global clinical transition guidelines if patient-specific notes are inconclusive.

---

## 4. Agent and Tools (Model Context Protocol - MCP)

### Agent Decision Logic (LangGraph)
The agent operates as a cyclic state machine orchestrating clinical inquiries:
- **Router Node:** Analyzes query intent to dispatch calls to the appropriate MCP tool.
- **Execution Node:** Invokes backend clinical microservices.
- **Grader & Rewriter Nodes:** Corrective RAG verification loop.
- **Human-in-the-Loop (HITL) Gate:** Any query requesting orders (e.g., "order home health", "adjust insulin dose") is marked `PENDING_CLINICIAN_REVIEW` and requires attending physician approval before committing.
- **Synthesis Node:** Generates evidence-grounded responses citing exact note sections and SHAP values.

```mermaid
flowchart TD
    UI["Clinician Dashboard / Chat UI (app.py)"] -->|"1. User Query + patient_id"| Agent["LLM Agent Controller (LangGraph + Local SLM via LM Studio)"]

    Agent -->|"Tool Call: get_patient_readmission_risk(patient_id)"| MCP["MCP Server (src/mcp_server.py)"]
    Agent -->|"Tool Call: query_clinical_notes(patient_id, query, top_k)"| MCP
    Agent -->|"Tool Call: get_guidelines(topic, top_k)"| MCP

    MCP -->|"Invoke Tabular Inference + TreeSHAP"| MLEngine["ML Risk Engine (XGBoost + TreeSHAP + ehr_patients.csv)"]
    MLEngine -->|"Return risk_score + top_3_shap_factors"| MCP

    MCP -->|"Retrieval Path 1: Cosine Search (where patient_id = X)"| VectorDB["Vector Database (ChromaDB / Local Cosine Store)"]
    MCP -->|"Retrieval Path 2: Cosine Search (where doc_type = clinical_guideline)"| VectorDB

    VectorDB -->|"Return Top-k Discharge Summary Chunks + Similarity Scores"| MCP
    VectorDB -->|"Return Top-k Guideline Passages + Similarity Scores"| MCP

    MCP -->|"Structured JSON Tool Outputs"| Agent

    Agent -->|"Evaluate Evidence Sufficiency"| Grader{"CRAG Context Grader"}
    Grader -->|"Insufficient / Partial"| Rewriter["Query Rewriter Node (Expand Clinical Acronyms)"]
    Rewriter -->|"Retry Retrieval Path: query_clinical_notes(patient_id, rewritten_query)"| MCP

    Grader -->|"Context Sufficient"| Synth["SLM Evidence-Grounded Synthesis"]
    Synth --> Safety{"High-Impact Clinical Order?"}
    Safety -->|"Read-Only Lookup"| UI
    Safety -->|"Intervention / Order"| HITL["Human-in-the-Loop Gate (PENDING_CLINICIAN_REVIEW)"]
    HITL -->|"Clinician Approved"| UI
    HITL -->|"Clinician Rejected"| Agent
```

### Exposed MCP Tools (`src/mcp_server.py`)
1. `get_patient_readmission_risk(patient_id: str)`: Executes XGBoost prediction and TreeSHAP calculation, returning probability, risk category, and top 3 SHAP feature attributions.
2. `query_clinical_notes(patient_id: str, query: str, top_k: int = 3)`: Metadata-filtered semantic search over patient discharge summaries.
3. `get_guidelines(topic: str, top_k: int = 2)`: Knowledge base search over evidence-based transition protocols.

---

## 5. Model Choices & Technical Rationale

| System Component | Model Selected | Alternatives | Rationale & Tradeoffs |
|---|---|---|---|
| **Predictive Classifier** | **XGBoost Classifier** | Logistic Regression, Random Forest, MLP | Handles non-linear lab thresholds, missing data, and tabular clinical interactions with state-of-the-art AUROC (0.78–0.83). Logistic Regression serves as the baseline. |
| **Explainability** | **TreeSHAP** | LIME, Integrated Gradients | Computes exact Shapley values in polynomial time for tree models, providing mathematically auditable feature attributions required by clinical governance. |
| **Chat / Agent SLM** | **Qwen2.5-7B-Instruct** / **Llama-3.2-3B** (via LM Studio) | Proprietary Cloud APIs (GPT-4o, Claude 3.5 Sonnet) | **HIPAA & Patient Privacy:** Protected Health Information (PHI) cannot leave on-premise infrastructure. Local SLMs run on standard hospital GPUs/CPUs, provide sub-second latency, structured JSON mode, and zero recurring API costs. |

### 5.1 Defining the SLM's Precise Role vs. Other System Components

A common architectural failure in clinical AI is asking a language model to compute numerical risk directly (leading to mathematical hallucinations) or using black-box ML without clinical narrative. We enforce a strict separation of concerns:

1. **Tabular Predictive Model (XGBoost):**
   - **Owns:** Calculating calibrated 30-day readmission risk probability $P(\text{Readmission} \mid X)$.
   - **Does NOT do:** Natural language interpretation, guideline lookup, or text generation.

2. **Explainability Engine (TreeSHAP):**
   - **Owns:** Calculating mathematical Shapley feature attributions ($\phi_i$) for the top-3 clinical risk drivers.
   - **Does NOT do:** Clinical prose synthesis or causal medical reasoning.

3. **Vector Database & RAG (ChromaDB):**
   - **Owns:** Deterministic, metadata-filtered semantic similarity retrieval over unstructured EHR discharge summaries and clinical guidelines.
   - **Does NOT do:** Query reformulation, relevance scoring, or safety enforcement.

4. **Small Language Model (SLM - Qwen2.5-7B / Llama-3.2):**
   - **Owns (Role Definition):**
     - **Intent Parsing & Tool Orchestration:** Interpreting free-form clinician queries and translating them into structured MCP tool calls.
     - **CRAG Context Grading:** Evaluating whether retrieved clinical passages contain sufficient evidence or whether query rewriting is required.
     - **Evidence-Grounded Clinical Synthesis:** Synthesizing the tabular SHAP outputs with the retrieved textual evidence into an auditable, physician-ready narrative that explicitly cites evidence sources and disclaims unverified facts.
     - **Human-in-the-Loop Safety Gate:** Identifying high-impact clinical intervention requests (e.g., medication changes, home health orders) and gating them for mandatory clinician approval.


---

## 6. Timeline and Weekly Plan (Week 6 to Week 14)

| Week | Milestone | Concrete Experiments & Deliverables |
|---|---|---|
| **Week 6** | **Architecture & Repo Setup** | Finalize RFC architecture document, review feedback on GitHub, configure virtual environment and repository structure. |
| **Week 7** | **Data Preprocessing & Baseline** | Train Logistic Regression baseline and XGBoost classifier on EHR dataset (`src/ml_model.py`); generate initial TreeSHAP summary plots. Benchmark AUROC, Brier calibration, and sensitivity. |
| **Week 8** | **Golden Dataset & Ingestion** | Curate 35+ clinical Q&A test cases (`gold_questions.jsonl`); set up semantic section chunking and ChromaDB ingestion pipeline (`src/rag_pipeline.py`). |
| **Week 9** | **RAG Pipeline Optimization** | **Experiment 1:** Compare Fixed-size chunking (200 words) vs. Semantic Section Chunking (90–120 words). Evaluate Hit Rate @ 1, Hit Rate @ 3, and MRR. |
| **Week 10** | **Tool & MCP Server Integration** | Package clinical tools into Model Context Protocol standard (`src/mcp_server.py`); test JSON-RPC schemas and error boundaries. |
| **Week 11** | **LangGraph Agent Workflow** | Implement cyclic agent loop with LangGraph (`src/agent.py`); integrate Context Grader, Query Rewriter, and Human-in-the-Loop safety check. |
| **Week 12** | **Evaluation & Prompt Experiments** | **Experiment 2:** Compare Zero-shot SLM vs. Naive RAG vs. Corrective Agentic RAG across Golden Dataset; measure faithfulness and tool precision. |
| **Week 13** | **Integration & Clinical UI** | Build interactive web dashboard (`app.py`); conduct end-to-end integration tests and latency profiling. |
| **Week 14** | **Final Presentation & Demo** | Deliver capstone slide deck, live clinical demonstration, project report, and finalized GitHub repository documentation. |

---

## Project Structure

```
readmission-prediction-assistant/
├── README.md                      # Complete Milestone 2 Architecture, Diagrams & Project Docs
├── RFC_ARCHITECTURE_AND_PLAN.md   # Dedicated RFC & Milestone 2 Specification Document
├── PRESENTATION_20MIN_DECK_AND_SCRIPT.md # 20-minute team progress presentation & script
├── requirements.txt               # Pinned dependencies
├── run_demo.py                    # Master end-to-end executable verification script
├── app.py                         # Interactive Clinical Dashboard & Chat UI (Port 8501)
├── golden_dataset/
│   └── gold_questions.jsonl       # 30+ physician-curated test cases with gold answers
├── data/
│   ├── ehr_patients.csv           # 200 synthetic EHR patient records with 30-day labels
│   ├── clinical_notes/            # Structured discharge summaries (P1001 - P1200)
│   └── guidelines/                # Heart Failure, Diabetes, COPD & Polypharmacy guidelines
├── src/
│   ├── data_generator.py          # Generates EHR data, discharge notes, and guidelines
│   ├── ml_model.py                # Logistic Regression, XGBoost, and TreeSHAP explainer
│   ├── rag_pipeline.py            # Validation, PHI masking, SHA-256 dedup, chunker, ChromaDB & CRAG
│   ├── mcp_server.py              # Model Context Protocol tool endpoints & dispatcher
│   ├── agent.py                   # LangGraph Agent state machine & LM Studio connector
│   ├── agent_harness.py           # Classroom Agent Evaluation Harness
│   └── evaluator.py               # Evaluates Hit Rate @ 1, 3, MRR, and context adherence
└── models/                        # Serialized ML model and evaluation metrics
```

---

## Verification & Testing

To test everything immediately on your workstation:
```bash
python run_demo.py
```
This runs the complete workflow in ~2 seconds, trains the models, builds the vector index, runs the golden evaluation benchmark, and demonstrates three live clinical agent queries with explanations!
