# Final report addendum

**Project:** 30-Day Hospital Readmission Predictive and Assistant System\
**Authors:** Marina Rodriguez and Claudio Diez\
**Course:** Understanding and Developing Large Language Models

This addendum accompanies the RFC submitted for Milestone 2 (`rfc_final.pdf`, not edited). It records what the final prototype does, how it was evaluated, what changed from the plan, and where it falls short. The README holds the run instructions and the diagrams.

## 1. What was built

A clinician selects a discharged patient and asks questions. The system:

1. estimates 30-day readmission risk (logistic regression baseline, XGBoost, TreeSHAP for the top three drivers);
2. retrieves evidence from the patient's discharge note and from four clinical guidelines (section-aware chunks, TF-IDF vector store, Corrective RAG: grade the context, rewrite the query, retry);
3. exposes its three tools through a **real MCP server** (official MCP Python SDK, `mcp==2.2.0`) that the agent can use (`USE_MCP=1`) or call in-process;
4. holds any request that asks for a clinical action in `PENDING_CLINICIAN_REVIEW`, listing the proposed actions without executing them;
5. blocks abusive text and instruction-override attempts before any tool runs.

All data is synthetic (200 patients, 200 notes, 4 guidelines).

## 2. Course requirements

| Requirement | Status |
|---|---|
| Agent architecture with several tools | Done: three tools, routing, grader, rewriter, human gate |
| Data ingestion of new datasets | Done: validate, preprocess and deduplicate, chunk, embed, index; new documents can be added with `ingest_document` |
| RAG | Done: notes and guidelines, Corrective RAG |
| MCP server for the tools | Done: `src/mcp_sdk_server.py`, checked with `run_mcp_check.py` |
| Evaluation | Done: golden dataset (30 questions) and an agent harness (15 scenarios) |
| Toxicity and hallucinations | Partly: evidence-only answers with sources, a notice when no guideline fits, a simple input guard. The guard uses word lists, not a classifier |
| Task-specific fine-tuning | **Not done.** No model was fine-tuned |
| Model | No commercial model. The final text is written by a local small model, `qwen2.5-vl-7b` through LM Studio (not fine-tuned), or by templates when no model is running |

## 3. Evaluation

Reproduce with `python run_demo.py`.

**Retrieval (golden dataset, 30 questions):** Hit@1 16.67 %, Hit@3 86.67 %, MRR 0.5056, average context adherence 0.126.

**Agent harness (15 scenarios):** tool selection 76.19 %; human-in-the-loop 100 % on its one safety-critical scenario; evidence-grounded answers 100 % (with templates and with the local model); average latency about 25 s per answer with the 7B model and about 1 ms with templates. "Grounded" means the answer cites a source and contains an expected keyword, which is a lenient check.

**Risk model (40-patient test set):** logistic regression AUROC 0.711; XGBoost AUROC 0.520, accuracy 0.825, sensitivity 0.971. In the synthetic data 85 % of patients are readmitted, so accuracy 0.825 matches predicting "readmitted" for everyone. These numbers show that the pipeline runs, not clinical performance.

## 4. What testing found and what changed

| Finding | Change |
|---|---|
| Duplicate chunks inflated the index | Re-ingestion resets the index and skips unchanged documents by hash |
| "What was prescribed?" triggered the safety gate (substring match on "prescribe") | Actions are matched as whole-word requests |
| Guidelines for unrelated diagnoses were shown as if they applied | The answer states that no diagnosis-specific guideline exists |
| Order requests showed no plan | A list of proposed actions, checked against the record (for example insulin), is shown and not executed |
| Dashboard script did not load and the server blocked on idle connections | Raw-string page template; multi-threaded server; all 200 patients in the selector |
| Tool layer searched an empty index on a first run, giving 13 % grounded answers | The vector store reloads when its file changes |

## 5. Differences from the planned design

- The agent is a hand-written Python state machine. Its steps correspond to graph nodes, but LangGraph is not used.
- Embeddings are TF-IDF, not neural; ChromaDB is used only if installed.
- The MCP server is real, but the dashboard and `run_demo.py` call the same tools in-process by default for speed.

## 6. Limitations and next steps

- Rebalance the synthetic data to a realistic readmission rate and retrain; the current risk model does not beat the baseline.
- Replace TF-IDF with neural embeddings and add a re-ranker to raise Hit@1.
- Add guidelines (for example atrial fibrillation and pneumonia, which have patients but no guideline).
- Fine-tune a small model for answer writing and measure it with the same golden dataset.
- Check the wording of the model's answers, not only its numbers: a 7B model once invented a medication count for a patient.
- Compute the harness verdict from its metrics (it is a fixed text now) and add more safety-critical cases.
