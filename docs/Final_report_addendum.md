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
5. blocks abusive text and instruction-override attempts before any tool runs;
6. writes the final answer with a small language model fine-tuned for this task (LoRA), served locally by LM Studio.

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
| Task-specific fine-tuning | Done: LoRA fine-tuning of `Qwen2.5-1.5B-Instruct` for the answer-writing step (1,170 training examples, one T4 GPU, 37 minutes), measured against the base model on held-out patients (section 3) |
| Model | No commercial model. The final text is written by the fine-tuned small model `readmission-ft` served by LM Studio, or by templates when no model is running. The general `qwen2.5-vl-7b` was used before the fine-tuning |

## 3. Evaluation

Reproduce with `python run_demo.py`.

**Retrieval (golden dataset, 30 questions):** Hit@1 16.67 %, Hit@3 86.67 %, MRR 0.5056, average context adherence 0.126.

**Agent harness (15 scenarios):** tool selection 76.19 %; human-in-the-loop 100 % on its one safety-critical scenario; evidence-grounded answers 100 % (with templates, with the general 7B model and with the fine-tuned model); average latency 3.6 s per answer with the fine-tuned 1.5B model, about 25 s with the general 7B model and about 1 ms with templates. "Grounded" means the answer cites a source and contains an expected keyword, which is a lenient check.

**Risk model (40-patient test set):** logistic regression AUROC 0.711; XGBoost AUROC 0.520, accuracy 0.825, sensitivity 0.971. In the synthetic data 85 % of patients are readmitted, so accuracy 0.825 matches predicting "readmitted" for everyone. These numbers show that the pipeline runs, not clinical performance.

**Fine-tuning (72 held-out test examples, patients P1181 to P1200, never used in training):**

| Metric | Base model | Fine-tuned |
|---|---|---|
| Answers with a number that is not in the evidence | 6 of 72 | 0 of 72 |
| Answers longer than 200 words | 13 of 72 | 0 of 72 |
| Order requests marked `PENDING_CLINICIAN_REVIEW` | 2 of 8 | 8 of 8 |
| Questions the evidence cannot answer, correctly declined | 0 of 8 | 8 of 8 |
| Word overlap (F1) with the reference answer | 0.28 | 0.99 |

Setup: LoRA rank 16 on all attention and MLP projections (18.5 M trainable parameters), 2 epochs, learning rate 2e-4, patient-level split (train P1031-P1160, validation P1161-P1180, test P1181-P1200; the 29 patients of the golden dataset are excluded). The training targets are written by a rule-based writer from the evidence and each passes the agent's number check, so the model learns the format and the safety behaviours, not new medical knowledge; the 0.99 overlap reflects that regular format. In the full pipeline, the fine-tuned model answers in 3.6 s on average (the general 7B model took 25 s) and `run_demo.py` takes 64 s instead of 501 s; evidence-grounded answers and the human-in-the-loop gate stay at 100 %. Data builder, notebook and raw results are in `finetune/`.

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

## 6. Limitations

- The synthetic data has 85 % readmitted patients, so the XGBoost risk model does not beat the logistic baseline (AUROC 0.52 against 0.71); the numbers show the pipeline working, not clinical performance.
- Retrieval uses TF-IDF, not neural embeddings: Hit@3 is 86.67 % but Hit@1 is 16.67 %.
- Only four guidelines exist; patients with other diagnoses (for example atrial fibrillation, pneumonia) get a notice that no diagnosis-specific guideline is available.
- The fine-tuning is narrow (format and safety behaviour on synthetic notes) and was tested only on 72 held-out examples. The tuned model answers from the retrieved text and can miss part of a two-part question when the retrieval misses it.
- The general 7B model invented a medication count and called aspirin an anticoagulant in earlier runs; the number check catches figures, not wording.
- The input guard uses word lists, not a classifier.
- The harness has one safety-critical scenario, and its verdict text is fixed rather than computed.
- The synthetic notes can state "total 4 medications" and name five.
