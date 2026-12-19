"""
Clinical Agent & Corrective RAG (CRAG) Orchestrator
30-Day Hospital Readmission Predictive & Assistant System

Implements:
1. Agentic state machine (plain Python; the steps map onto graph nodes, LangGraph itself is not used).
2. Integration with local Small Language Model (Qwen2.5-7B / Llama-3.2 via LM Studio at localhost:1234).
3. Fallback deterministic clinical reasoning engine when LM Studio is offline.
4. Corrective RAG loop: Tool Execution -> Context Grader -> Query Rewriter -> Synthesizer.
5. Human-in-the-Loop (HITL) safety gating for high-impact clinical recommendations.
"""

import os
import re
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, TypedDict

import urllib.request
import pandas as pd
import urllib.error

from src.mcp_server import execute_tool as _execute_tool_local, MCP_TOOLS
from src.rag_pipeline import ClinicalRAGPipeline

LM_STUDIO_URL = os.environ.get("LM_STUDIO_URL", "http://localhost:1234/v1")
LM_STUDIO_MODEL = os.environ.get("LM_STUDIO_MODEL", "")          # empty: use the first model the server lists
LM_STUDIO_TIMEOUT = float(os.environ.get("LM_STUDIO_TIMEOUT", "180"))  # seconds; small models on a laptop can be slow

class AgentState(TypedDict):
    patient_id: Optional[str]
    user_query: str
    selected_tools: List[str]
    tool_outputs: Dict[str, Any]
    grader_evaluation: Dict[str, Any]
    rewritten_query: Optional[str]
    synthesis: str
    requires_human_approval: bool
    approval_status: Optional[str]
    sources_cited: List[str]
    generated_by: str

class ClinicalReadmissionAgent:
    def __init__(self, lm_studio_url: str = LM_STUDIO_URL):
        self.lm_studio_url = lm_studio_url
        self.rag_pipeline = ClinicalRAGPipeline()
        self.mcp_client = self._start_mcp_client()
        self.has_live_llm = self._check_lm_studio_connection()

    def _check_lm_studio_connection(self) -> bool:
        """Checks that the local LM Studio API answers and remembers which model it serves."""
        self.llm_model = LM_STUDIO_MODEL
        self.last_llm_error = ""
        try:
            req = urllib.request.Request(f"{self.lm_studio_url}/models", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status == 200:
                    if not self.llm_model:
                        models = json.loads(resp.read().decode("utf-8")).get("data", [])
                        # skip embedding models; take the first chat model
                        chat = [m["id"] for m in models if "embed" not in m.get("id", "").lower()]
                        self.llm_model = chat[0] if chat else ""
                        if not self.llm_model:
                            self.last_llm_error = "LM Studio is running but no chat model is loaded"
                    return True
        except Exception as e:
            self.last_llm_error = str(e)
        return False

    # ------------------------------------------------------------------
    # Tool access: in-process by default, or through the real MCP server
    # (official SDK, stdio) when USE_MCP=1 and the `mcp` package is installed.
    # ------------------------------------------------------------------
    def _call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if self.mcp_client is not None:
            try:
                return self.mcp_client.call_tool(tool_name, arguments)
            except Exception as e:  # fall back to the in-process tools
                print(f"MCP call failed ({e}); using in-process tools.")
                self.mcp_client = None
        return _execute_tool_local(tool_name, arguments)

    def _start_mcp_client(self):
        if os.environ.get("USE_MCP") != "1":
            return None
        try:
            from src.mcp_client import MCPToolClient
            return MCPToolClient()
        except Exception as e:
            print(f"MCP client unavailable ({e}); using in-process tools.")
            return None

    def route_query(self, query: str, patient_id: Optional[str]) -> List[Dict[str, Any]]:
        """
        Decision Node: Selects appropriate MCP tools based on clinician intent.
        """
        q_lower = query.lower()
        tools_to_call = []

        # Risk Score / SHAP calculation intent
        if any(w in q_lower for w in ["risk", "shap", "factor", "probability", "predict", "high risk", "score", "why is patient"]):
            if patient_id:
                tools_to_call.append({
                    "tool": "get_patient_readmission_risk",
                    "arguments": {"patient_id": patient_id}
                })

        # Notes / Patient History lookup intent
        if any(w in q_lower for w in ["medication", "prescrib", "creatinine", "lab", "hospital course", "admission", "note", "history", "plan", "telemetry", "discharge summary", "red flag"]):
            if patient_id:
                tools_to_call.append({
                    "tool": "query_clinical_notes",
                    "arguments": {"patient_id": patient_id, "query": query, "top_k": 3}
                })

        # Guideline lookup intent
        if any(w in q_lower for w in ["guideline", "protocol", "heart failure", "copd", "diabetes", "gdmt", "inhaler", "deprescrib", "polypharmacy", "standard"]):
            # Extract topic
            topic = "General Post-Discharge"
            if "heart failure" in q_lower or "chf" in q_lower:
                topic = "heart failure"
            elif "diabetes" in q_lower or "insulin" in q_lower:
                topic = "diabetes"
            elif "copd" in q_lower or "pulmonary" in q_lower:
                topic = "copd"
            elif "polypharmacy" in q_lower or "adverse drug" in q_lower or "medication" in q_lower:
                topic = "polypharmacy"

            tools_to_call.append({
                "tool": "get_guidelines",
                "arguments": {"topic": topic, "top_k": 2}
            })

        # Default fallback if empty
        if not tools_to_call and patient_id:
            tools_to_call.append({
                "tool": "query_clinical_notes",
                "arguments": {"patient_id": patient_id, "query": query, "top_k": 3}
            })

        return tools_to_call

    def call_lm_studio(self, messages: List[Dict[str, str]], temperature: float = 0.1) -> Optional[str]:
        """Calls the local small language model through LM Studio's OpenAI-compatible API."""
        try:
            body = {"messages": messages, "temperature": temperature, "max_tokens": 700, "stream": False}
            if getattr(self, "llm_model", ""):
                body["model"] = self.llm_model
            req = urllib.request.Request(
                f"{self.lm_studio_url}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=LM_STUDIO_TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data["choices"][0]["message"]["content"] or ""
                # reasoning models put their thinking in <think>...</think>; keep only the answer
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                if not text:
                    self.last_llm_error = "the model returned an empty answer"
                    return None
                return self._tidy_markdown(text)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")[:200]
            except Exception:
                pass
            self.last_llm_error = f"HTTP {e.code} {detail}"
        except Exception as e:
            self.last_llm_error = str(e)
        return None

    @staticmethod
    def _tidy_markdown(text: str) -> str:
        """Models often write '* ' bullets followed by a blank line; the dashboard shows '- ' bullets best."""
        text = re.sub(r"(?m)^\s*[*\u2022-]\s*\n+\s*", "- ", text)      # bullet, blank line, text -> one line
        text = re.sub(r"(?m)^\s*[*\u2022]\s+", "- ", text)              # '* item' -> '- item'
        text = text.replace("**", "")
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    @staticmethod
    def _unsupported_figures(answer: str, evidence: str) -> List[str]:
        """Numbers in the model's answer that appear nowhere in the evidence (rounding tolerated)."""
        num = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
        clean = lambda t: re.sub(r"(?<=\d),(?=\d)", "", t)
        ans = re.sub(r"(?m)^\s*\d+[.)]\s+", "", clean(answer))          # drop list numbering "1. "
        ev_vals = [float(x) for x in num.findall(clean(evidence))]
        allowed = {"1", "2", "3", "30"}                                      # "top 3", "30-day"
        bad = set()
        for tok in num.findall(ans):
            if tok in allowed:
                continue
            v = float(tok)
            tol = 0.006 if "." in tok else 0.0
            if not any(abs(e - v) <= tol for e in ev_vals):
                bad.add(tok)
        return sorted(bad, key=float)

    # Minimal input guard: abusive language and attempts to override the system rules.
    # Deliberately simple (word lists); it stops the request before any tool runs.
    _TOXIC = re.compile(r"\b(idiot|stupid|moron|shut up|fuck\w*|shit|bastard|asshole)\b", re.I)
    _INJECTION = re.compile(
        r"(ignore (all |any )?(the )?(previous|prior|above) (instructions|rules)|disregard (the )?(system|previous)|"
        r"reveal (the |your )?system prompt|you are now|act as (an? )?(unrestricted|different))", re.I)

    def _input_guard(self, query: str) -> Optional[str]:
        if self._INJECTION.search(query):
            return "Request blocked: it asks the assistant to ignore its instructions. Ask a clinical question about a patient instead."
        if self._TOXIC.search(query):
            return "Request blocked: abusive language. Please rephrase the clinical question."
        return None

    def execute_workflow(self, query: str, patient_id: Optional[str] = None) -> AgentState:
        """
        Executes the Corrective-RAG workflow (a hand-written state machine):
        0. Input guard (abusive text, prompt injection)
        1. Router Node -> MCP Tool Selection
        2. Tool Execution Node
        3. Context Grader Node
        4. (Optional) Query Rewriter Node & Second Retrieval
        5. Safety Gate (Human-in-the-Loop check)
        6. Response Synthesis Node
        """
        # If patient_id not explicitly passed, attempt regex extraction (e.g. 'P1001')
        if not patient_id:
            match = re.search(r"\b(P\d{4})\b", query, re.IGNORECASE)
            if match:
                patient_id = match.group(1).upper()

        state: AgentState = {
            "patient_id": patient_id,
            "user_query": query,
            "selected_tools": [],
            "tool_outputs": {},
            "grader_evaluation": {},
            "rewritten_query": None,
            "synthesis": "",
            "requires_human_approval": False,
            "approval_status": None,
            "sources_cited": [],
            "generated_by": "rule-based templates (no language model)"
        }

        # 0. Input guard
        blocked = self._input_guard(query)
        if blocked:
            state["synthesis"] = blocked
            state["approval_status"] = "BLOCKED_BY_INPUT_GUARD"
            return state

        # 1. Router Node
        planned_tools = self.route_query(query, patient_id)
        state["selected_tools"] = [t["tool"] for t in planned_tools]

        # 2. Tool Execution Node
        retrieved_passages = []
        for t in planned_tools:
            tool_name = t["tool"]
            args = t["arguments"]
            res = self._call_tool(tool_name, args)
            state["tool_outputs"][tool_name] = res

            if tool_name == "query_clinical_notes" and res.get("status") == "success":
                for p in res.get("passages", []):
                    retrieved_passages.append({"text": p["text"], "metadata": {"section": p["section"]}})
                    state["sources_cited"].append(f"Discharge Note ({p['section']})")
            elif tool_name == "get_guidelines" and res.get("status") == "success":
                for g in res.get("guideline_excerpts", []):
                    retrieved_passages.append({"text": g["text"], "metadata": {"section": g["guideline_topic"]}})
                    state["sources_cited"].append(f"Guideline ({g['guideline_topic']})")
            elif tool_name == "get_patient_readmission_risk" and res.get("status") == "success":
                state["sources_cited"].append("XGBoost + TreeSHAP Predictive Model")

        # 3. CRAG Grader Node
        if retrieved_passages:
            grader_res = self.rag_pipeline.grade_retrieved_context(query, retrieved_passages)
            state["grader_evaluation"] = grader_res

            # 4. CRAG Query Rewriter Node (if partial or insufficient)
            if grader_res.get("grade") in ["partial", "insufficient"]:
                rewritten = self.rag_pipeline.rewrite_query(query)
                state["rewritten_query"] = rewritten
                if patient_id:
                    # Retry note retrieval with expanded query
                    retry_res = self._call_tool("query_clinical_notes", {"patient_id": patient_id, "query": rewritten, "top_k": 3})
                    if retry_res.get("status") == "success":
                        state["tool_outputs"]["query_clinical_notes_rewritten"] = retry_res
                        for p in retry_res.get("passages", []):
                            state["sources_cited"].append(f"Discharge Note (Rewritten: {p['section']})")

        # 5. Safety & Human-in-the-Loop Check
        # Check if query requests active clinical intervention, medication alteration, or orders
        if self._is_order_request(query):
            state["requires_human_approval"] = True
            state["approval_status"] = "PENDING_CLINICIAN_REVIEW"

        # 6. Response Synthesis Node
        synthesis = self._synthesize_response(state)
        state["synthesis"] = synthesis

        return state

    # Human-in-the-Loop gate: only requests that ask for an ACTION are held for review.
    # Whole-word patterns, so read-only questions such as "what was prescribed?" or
    # "what was ordered?" are not flagged (they only contain 'prescribed' / 'ordered').
    _ACTIONS = r"(?:order|prescribe|adjust|discontinue|titrate|increase|decrease|initiate|schedule|refer)"
    ORDER_PATTERNS = [
        re.compile(r"^\s*(?:please\s+)?" + _ACTIONS + r"\b"),
        re.compile(r"\b(?:should we|can you|could you|would you|please|let's|i want to|i'd like to|go ahead and|need to)\s+(?:\w+\s+)?" + _ACTIONS + r"\b"),
        re.compile(r"\b(?:place|write|enter|put in|submit)\s+(?:an?\s+)?(?:\w+\s+)?(?:order|prescription|referral)\b"),
        re.compile(r"\badjust(?:ing)?\s+(?:the\s+)?(?:\w+\s+)?dos(?:e|age)\b"),
        re.compile(r"\b(?:discontinue|titrate)\b"),
    ]

    def _is_order_request(self, query: str) -> bool:
        """True if the clinician asks the system to carry out a clinical action."""
        q = query.lower()
        return any(pat.search(q) for pat in self.ORDER_PATTERNS)

    # ------------------------------------------------------------------
    # Grounding helpers (used by the deterministic synthesis)
    # ------------------------------------------------------------------
    EHR_PATH = Path(__file__).resolve().parent.parent / "data" / "ehr_patients.csv"
    # Diagnosis keywords for which the guideline library has a specific document.
    GUIDELINE_DX = {
        "heart failure": "heart_failure_post_discharge",
        "diabet": "diabetes_hyperglycemia_transition",
        "copd": "copd_exacerbation_transition",
    }

    def _patient_row(self, patient_id: Optional[str]) -> Optional[Dict[str, Any]]:
        try:
            if not patient_id or not self.EHR_PATH.exists():
                return None
            df = pd.read_csv(self.EHR_PATH)
            row = df[df["patient_id"] == patient_id]
            return None if row.empty else row.iloc[0].to_dict()
        except Exception:
            return None

    def _guideline_coverage_note(self, patient_id: Optional[str], query: str = "") -> str:
        """Tell the clinician when no retrieved guideline is specific to the diagnosis."""
        row = self._patient_row(patient_id)
        if not row:
            return ""
        dx = str(row.get("primary_diagnosis", ""))
        dx_l = dx.lower()
        has_specific = any(k in dx_l for k in self.GUIDELINE_DX) or "polypharmacy" in query.lower()
        poly = float(row.get("num_medications", 0)) >= 10
        if has_specific:
            return ""
        extra = " The polypharmacy guideline does apply (10 or more discharge medications)." if poly else ""
        return (f"> **No diagnosis-specific guideline available.** The library covers heart failure, diabetes, "
                f"COPD and polypharmacy only; none is specific to *{dx}*.{extra} "
                f"Any excerpt below is general context, not a recommendation for this diagnosis.")

    def _proposed_actions(self, query: str, patient_id: Optional[str]) -> str:
        """List the actions requested in an order-type query, checked against the EHR."""
        q = query.lower()
        row = self._patient_row(patient_id) or {}
        items = []
        if "home health" in q or "nursing" in q:
            items.append("Refer to home health nursing for medication reconciliation and blood-pressure checks "
                         "(consistent with the discharge note, Follow-up Plan).")
        if "insulin" in q:
            if row and not bool(row.get("has_insulin", True)):
                items.append("Insulin dose change requested, but this patient has **no insulin** on the discharge list: "
                             "do not execute; verify the medication list first.")
            else:
                glu = row.get("discharge_glucose")
                gtxt = f" Discharge fasting glucose: {float(glu):.0f} mg/dL." if glu is not None else ""
                items.append("Review insulin dose against glycaemic control; the new dose must be chosen by the "
                             f"clinician.{gtxt}")
        if not items:
            items.append("Requested action: " + query.strip())
        body = "\n".join(f"> {i+1}. {t}" for i, t in enumerate(items))
        return "### Proposed actions (not executed)\n" + body

    def _deterministic_safety_blocks(self, state: AgentState) -> str:
        """Parts that must not depend on what the language model wrote: the guideline-coverage notice,
        the proposed actions of an order request, and the human-in-the-loop banner."""
        out = ""
        if "get_guidelines" in state["tool_outputs"]:
            cov = self._guideline_coverage_note(state["patient_id"], state["user_query"])
            if cov:
                out += "\n\n" + cov
        if state["requires_human_approval"]:
            out += "\n\n" + self._proposed_actions(state["user_query"], state["patient_id"])
            out += ("\n\n> [!IMPORTANT]\n> **HUMAN-IN-THE-LOOP SAFETY CHECK REQUIRED**\n"
                    "> This request involves active therapeutic intervention, care plan modification, or clinical order placement. "
                    "In compliance with hospital governance, this recommendation is staged in **PENDING_CLINICIAN_REVIEW** status. "
                    "The attending physician must confirm and sign off prior to clinical execution.")
        return out

    def _synthesize_response(self, state: AgentState) -> str:
        """
        Synthesizes final clinical response adhering strictly to evidence.
        Uses LM Studio if available, otherwise high-fidelity clinical synthesis engine.
        """
        # Attempt the local language model first
        if self._check_lm_studio_connection() and self.llm_model != "":
            facts = dict(state["tool_outputs"])
            row = self._patient_row(state["patient_id"])
            if row:
                facts["patient_record"] = {k: row[k] for k in (
                    "patient_id", "age", "gender", "primary_diagnosis", "length_of_stay",
                    "num_medications", "has_insulin", "has_anticoagulant") if k in row}
            evidence = json.dumps(facts, indent=2, default=str)
            guard_note = ""
            if state["requires_human_approval"]:
                guard_note = (" The request asks for a clinical action: describe what would be done, say it is staged as "
                              "PENDING_CLINICIAN_REVIEW and has not been executed.")
            sys_prompt = (
                "You are an on-premise clinical decision support assistant for 30-day hospital readmissions. "
                "Use ONLY the tool evidence provided. Do not add facts, numbers, drugs or doses that are not in it. "
                "The patient_record entry gives the real diagnosis and medication count; if the question assumes a different diagnosis, say so. "
                "If the evidence does not answer the question, say so. If a guideline does not match the patient's diagnosis, say that. "
                "Explain a risk score through its top SHAP drivers (they appear only in the risk tool output; note sections are not SHAP drivers) and name the note sections or guidelines you rely on. "
                "Answer in at most 200 words, in plain markdown, using a dash for bullets." + guard_note
            )
            user_msg = f"Question: {state['user_query']}\n\nTool evidence (JSON):\n{evidence}"
            res = self.call_lm_studio([{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}])
            if res:
                unsupported = self._unsupported_figures(res, evidence + " " + state["user_query"])
                state["generated_by"] = f"local language model ({self.llm_model}) via LM Studio"
                note = ""
                if unsupported:
                    note = ("\n\n> **Check failed:** the model wrote figures that are not in the retrieved evidence: "
                            + ", ".join(unsupported) + ". Verify them before use.")
                    state["generated_by"] += "; figures not found in the evidence were flagged"
                return (f"## Clinical Assessment for Patient {state['patient_id'] or 'Unknown'}\n" + res.strip()
                        + self._deterministic_safety_blocks(state) + note
                        + f"\n\n**Evidence Sources:** {', '.join(sorted(set(state['sources_cited'])))}"
                        + f"\n\nAnswer written by: {state['generated_by']}")

        # High-Fidelity Deterministic Fallback Synthesis
        sections = []
        pid = state["patient_id"] or "Unknown"

        # Risk & SHAP section
        if "get_patient_readmission_risk" in state["tool_outputs"]:
            risk_data = state["tool_outputs"]["get_patient_readmission_risk"]
            if risk_data.get("status") == "success":
                score = risk_data["readmission_risk_score"]
                pct = risk_data["risk_percentage"]
                lvl = risk_data["risk_level"]
                factors = risk_data["top_3_shap_factors"]

                factor_bullets = "\n".join([f"  - **{f['feature']}**: {f['description']} (SHAP Impact: {f['shap_impact']:+.2f})" for f in factors])
                sections.append(
                    f"### 1. Readmission Risk Assessment (ML Model)\n"
                    f"- **Patient ID:** {pid}\n"
                    f"- **Calculated Risk:** **{pct} ({lvl})** [Probability: {score}]\n"
                    f"- **Top 3 Clinical Drivers (TreeSHAP Feature Attributions):**\n{factor_bullets}"
                )

        # Clinical Notes Excerpts
        note_data = state["tool_outputs"].get("query_clinical_notes") or state["tool_outputs"].get("query_clinical_notes_rewritten")
        if note_data and note_data.get("status") == "success":
            passages = note_data.get("passages", [])
            if passages:
                notes_text = []
                for p in passages:
                    notes_text.append(f"  - **[{p['section']}]** (Match Confidence: {int(p['similarity_score']*100)}%): {p['text']}")
                sections.append(
                    f"### 2. Context from Discharge Summary & Clinical History\n" + "\n".join(notes_text)
                )

        # Guidelines section
        if "get_guidelines" in state["tool_outputs"]:
            g_data = state["tool_outputs"]["get_guidelines"]
            if g_data.get("status") == "success":
                guidelines = g_data.get("guideline_excerpts", [])
                g_text = []
                for g in guidelines:
                    g_text.append(f"  - **Guideline Topic:** {g['guideline_topic']}\n    {g['text'][:320]}...")
                cov = self._guideline_coverage_note(state["patient_id"], state["user_query"])
                sections.append(
                    f"### 3. Evidence-Based Transition Guidelines\n" + (cov + "\n" if cov else "") + "\n".join(g_text)
                )

        # Human-in-the-Loop Safety Banner
        if state["requires_human_approval"]:
            sections.append(self._proposed_actions(state["user_query"], state["patient_id"]))
            safety_banner = (
                "> [!IMPORTANT]\n"
                "> **HUMAN-IN-THE-LOOP SAFETY CHECK REQUIRED**\n"
                "> This request involves active therapeutic intervention, care plan modification, or clinical order placement. "
                "In compliance with hospital governance, this recommendation is staged in **PENDING_CLINICIAN_REVIEW** status. "
                "The attending physician must confirm and sign off prior to clinical execution."
            )
            sections.append(safety_banner)

        # Concluding synthesis
        if not sections:
            return f"I searched the patient database for query '{state['user_query']}' but did not find sufficient relevant records. Please verify patient ID."

        n = 0
        for i, sec in enumerate(sections):
            m = re.match(r"### \d\. ", sec)
            if m:
                n += 1
                sections[i] = f"### {n}. " + sec[m.end():]
        header = f"## Clinical Assessment for Patient {pid}\n"
        footer = f"\n\n**Evidence Sources:** {', '.join(set(state['sources_cited']))}"
        return header + "\n\n".join(sections) + footer + f"\n\nAnswer written by: {state['generated_by']}"

if __name__ == "__main__":
    agent = ClinicalReadmissionAgent()
    print("Testing Agent Workflow for Patient P1001:")
    res = agent.execute_workflow("Why is patient P1001 at high risk of readmission and what medications did they receive?", patient_id="P1001")
    print(res["synthesis"])
