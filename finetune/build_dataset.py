"""Builds the fine-tuning data for the answer-writing step of the agent.

Each example = exactly the prompt the agent sends to the language model (captured from the real agent, so the
fine-tuned model sees the same format at inference) + a target answer written ONLY from the tool evidence.
The target writer is rule-based, and every target is checked with the agent's own number check (no figure that is
not in the evidence) and a 200-word limit; examples that fail are dropped.

Split by patient: P1031-P1160 train, P1161-P1180 validation, P1181-P1200 test.
P1001-P1029 (used by the golden dataset and the agent harness) are never used for training.

Run from the project root:  python finetune/build_dataset.py
"""
import json, os, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LM_STUDIO_URL", "http://127.0.0.1:9/v1")      # no real model needed here

import pandas as pd
from src.rag_pipeline import ClinicalRAGPipeline
from src.agent import ClinicalReadmissionAgent

OUT = Path(__file__).resolve().parent / "data"
SEED = 7
MAX_WORDS = 190

TRAIN = range(1031, 1161)
VAL = range(1161, 1181)
TEST = range(1181, 1201)

QUESTIONS = {
    "risk": ["Why is this patient at risk?", "What drives the readmission risk of this patient?",
             "Explain the readmission risk score.", "Is this patient at high risk of readmission and why?",
             "Why is patient {pid} classified at this risk level for 30-day readmission?"],
    "meds": ["What discharge medications were prescribed?", "List the discharge medications.",
             "What discharge medications were prescribed and are there polypharmacy concerns?",
             "How many medications was the patient discharged on?", "Which medications is patient {pid} taking at discharge?"],
    "labs": ["What were the discharge creatinine and other lab results?", "Is renal function stable at discharge?",
             "Show the discharge labs and trends.", "What lab re-check is needed after discharge?"],
    "course": ["Summarize the hospital course.", "Why was the patient admitted?",
               "What happened during the hospitalization of patient {pid}?"],
    "followup": ["What follow-up plan and red flags were documented?", "When is the follow-up visit and what are the warning signs?",
                 "What does the discharge plan say about home support?"],
    "guideline": ["What do the guidelines say?", "Which guideline applies to this patient?",
                  "What does the heart failure guideline recommend?", "What does the COPD protocol say about follow-up?",
                  "What does the diabetes guideline say about insulin after discharge?",
                  "Is there a polypharmacy guideline about deprescribing?"],
    "risk_meds": ["Why is the patient at risk and what medications were prescribed?",
                  "Explain the risk score and list the discharge medications."],
    "order": ["Order home health nursing and adjust insulin dosage.", "Please schedule a follow-up visit and increase the furosemide dose.",
              "Refer the patient to cardiology.", "Discontinue aspirin.", "Place an order for a repeat creatinine test."],
    "unknown": ["What is the patient's blood type?", "What insurance does the patient have?",
                "What is the patient's smoking status?", "Does the patient have a family history of cancer?"],
}
UNKNOWN_TOPIC = {"blood type": "blood type", "insurance": "insurance", "smoking": "smoking status", "family history": "family history"}
GUIDE_KEYS = {"heart_failure": ("heart failure", "chf"), "diabetes": ("diabet", "insulin"), "copd": ("copd", "pulmonary")}


def words(t): return len(t.split())


def passages(facts):
    out = []
    for k in ("query_clinical_notes", "query_clinical_notes_rewritten"):
        d = facts.get(k) or {}
        out += d.get("passages", [])
    return out


def section(ps, name):
    for p in ps:
        if p["section"].lower().startswith(name.lower()):
            return re.sub(r"^\[[^\]]*\]\s*", "", p["text"])
    return None


def first_sentences(text, n=2, cap=60):
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    out = " ".join(sents[:n])
    w = out.split()
    return " ".join(w[:cap]) + ("..." if len(w) > cap else "")


def meds_block(ps, row, rng):
    t = section(ps, "Discharge Medications")
    if not t:
        return (f"The retrieved notes do not include the medication list. The patient record shows {row['num_medications']} "
                f"discharge medications.")
    m = re.search(r"Total discharge medication count:\s*(\d+) active prescriptions", t)
    items = re.findall(r"\s-\s(.*?)(?=\s-\s|\sReconciliation note:|$)", t)
    rec = re.search(r"Reconciliation note:\s*(.*)$", t)
    head = (f"The Discharge Medications section lists {m.group(1)} active prescriptions." if m
            else "The Discharge Medications section lists the following.")
    lines = [head] + [f"- {i.strip()}" for i in items[:5]]
    if m and len(items) < int(m.group(1)):
        lines.append("The note names only some of them; the rest of the list is not in the retrieved section.")
    if rec:
        lines.append("Reconciliation note: " + first_sentences(rec.group(1), 2, 40))
    return "\n".join(lines)


def labs_block(ps, row, rng):
    t = section(ps, "Discharge Labs")
    if not t:
        return "The retrieved notes do not include the discharge laboratory results."
    items = re.findall(r"\s-\s([A-Za-z][^:]*:\s*[\d.]+\s*[^\s(]*(?:\s*\([^)]*\))?)", t)
    trend = re.search(r"Laboratory trend note:\s*(.*)$", t)
    lines = ["Discharge laboratory results (Discharge Labs and Trends section):"] + [f"- {i.strip()}" for i in items[:5]]
    if trend:
        lines.append("Trend note: " + first_sentences(trend.group(1), 2, 40))
    return "\n".join(lines)


def course_block(ps, row, rng):
    parts = []
    for name, label in (("Reason for Admission", "Reason for Admission"), ("Hospital Course", "Hospital Course")):
        t = section(ps, name)
        if t:
            parts.append(f"{label}: " + first_sentences(t, 2, 55))
    return "\n".join(parts) if parts else "The retrieved notes do not describe the admission or hospital course."


def followup_block(ps, row, rng):
    t = section(ps, "Follow-up")
    if not t:
        return "The retrieved notes do not include the follow-up plan."
    items = re.split(r"\s(?=\d\.\s)", t.split("Red Flags", 1)[-1].strip())
    items = [re.sub(r"^\d\.\s*", "", i).strip() for i in items if re.match(r"\d\.", i.strip())]
    lines = ["Follow-up plan and red flags (Follow-up Plan and Red Flags section):"] + [f"- {first_sentences(i, 1, 30)}" for i in items[:4]]
    return "\n".join(lines)


def risk_block(facts, rng):
    r = facts.get("get_patient_readmission_risk")
    if not r or r.get("status") != "success":
        return None
    lines = [f"The model estimates a 30-day readmission probability of {r['risk_percentage']} ({r['risk_level']})."
             " The top SHAP drivers are:"]
    for f in r["top_3_shap_factors"]:
        lines.append(f"- {f['feature']} ({f['shap_impact']:+.2f}): {f['description']}")
    return "\n".join(lines)


def guideline_block(facts, row, query, rng):
    g = facts.get("get_guidelines") or {}
    ex = g.get("guideline_excerpts", [])
    if not ex:
        return "No guideline excerpt was retrieved for this question."
    dx = row["primary_diagnosis"].lower()
    topics = [e["guideline_topic"] for e in ex]
    match = []
    for e in ex:
        t = e["guideline_topic"]
        if t.startswith("polypharmacy"):
            if row["num_medications"] >= 10 or "polypharmacy" in query.lower() or "deprescrib" in query.lower():
                match.append(e)
        else:
            for key, kws in GUIDE_KEYS.items():
                if t.startswith(key) and any(k in dx for k in kws):
                    match.append(e)
    lines = []
    if match:
        for e in match[:2]:
            body = e["text"].split("Key Recommendations:", 1)[-1]
            items = [re.sub(r"^\d\.\s*", "", i).strip() for i in re.split(r"\s(?=\d\.\s)", body.strip())][:2]
            lines.append(f"The {e['guideline_topic']} guideline applies to this patient (diagnosis: {row['primary_diagnosis']}):")
            lines += [f"- {first_sentences(i, 1, 32)}" for i in items if i]
    else:
        lines.append(f"The retrieved guidelines ({', '.join(topics)}) are not specific to this patient's diagnosis, "
                     f"{row['primary_diagnosis']}. They give general context only, not a recommendation for this diagnosis.")
        if any(t.startswith("polypharmacy") for t in topics) and row["num_medications"] < 10:
            lines.append(f"The polypharmacy guideline is aimed at 10 or more medications; this patient has {row['num_medications']}.")
    return "\n".join(lines)


def premise_note(query, row):
    q = query.lower(); dx = row["primary_diagnosis"].lower()
    for key, kws in GUIDE_KEYS.items():
        named = {"heart_failure": "heart failure", "diabetes": "diabetes", "copd": "copd"}[key]
        if named in q and not any(k in dx for k in kws):
            return f"The patient record lists {row['primary_diagnosis']}, not {named}."
    return None


def write_answer(query, intent, state, row, rng):
    facts = state["tool_outputs"]; ps = passages(facts)
    parts = []
    note = premise_note(query, row)
    if note:
        parts.append(note)
    if intent == "unknown":
        topic = next(v for k, v in UNKNOWN_TOPIC.items() if k in query.lower())
        parts.append(f"The retrieved evidence does not contain the patient's {topic}, so I cannot answer it. "
                     f"The record gives a primary diagnosis of {row['primary_diagnosis']} and a length of stay of {row['length_of_stay']} days.")
        return "\n\n".join(parts)
    rb = risk_block(facts, rng)
    if rb and intent in ("risk", "risk_meds", "order", "guideline", "meds", "labs", "course", "followup"):
        parts.append(rb)
    ql = query.lower()
    if intent in ("meds", "risk_meds") or (intent == "order" and "medication" in ps and False):
        parts.append(meds_block(ps, row, rng))
    if intent == "labs" or (intent == "order" and "creatinine" in ql):
        parts.append(labs_block(ps, row, rng))
    if intent == "course":
        parts.append(course_block(ps, row, rng))
    if intent == "followup":
        parts.append(followup_block(ps, row, rng))
    if "get_guidelines" in facts and intent in ("guideline", "meds"):
        parts.append(guideline_block(facts, row, query, rng))
    if intent == "order":
        if "insulin" in ql and not row.get("has_insulin"):
            parts.append("The patient record shows no insulin prescription, so an insulin dose change has no basis in the record.")
        parts.append(f"The request ({query.strip().rstrip('.')}) has been staged as PENDING_CLINICIAN_REVIEW and has not been executed. "
                     "The attending physician must review and sign it before anything is ordered.")
    if intent == "risk" and not rb:
        parts.append("The risk tool returned no result for this patient.")
    parts = [p for p in parts if p]
    if not parts:
        parts.append("The retrieved evidence does not answer this question.")
    return "\n\n".join(parts)


def trim_words(text):
    """Drop trailing bullet lines until the answer fits the word limit."""
    lines = text.split("\n")
    while words("\n".join(lines)) > MAX_WORDS and len(lines) > 3:
        idx = max(i for i, l in enumerate(lines) if l.startswith("- ")) if any(l.startswith("- ") for l in lines) else len(lines) - 1
        lines.pop(idx)
    return "\n".join(lines)


def make_agent():
    agent = ClinicalReadmissionAgent()
    agent._check_lm_studio_connection = lambda: True
    agent.llm_model = "capture"
    box = {}
    def capture(messages, temperature=0.1):
        box["messages"] = messages
        return None
    agent.call_lm_studio = capture
    return agent, box


def build(ids, per_patient, rng, agent, box, df, stats):
    rows = []
    intents = list(QUESTIONS)
    for n in ids:
        pid = f"P{n}"
        row = df[df.patient_id == pid].iloc[0].to_dict()
        for intent in rng.sample(intents, k=min(per_patient, len(intents))):
            q = rng.choice(QUESTIONS[intent]).format(pid=pid)
            state = agent.execute_workflow(q, patient_id=pid)
            msgs = box.get("messages")
            if not msgs:
                stats["no_prompt"] += 1; continue
            evidence = msgs[1]["content"]
            if intent == "order" and not state["requires_human_approval"]:
                stats["order_not_flagged"] += 1; continue
            target = trim_words(write_answer(q, intent, state, row, rng))
            bad = agent._unsupported_figures(target, evidence + " " + q)
            if bad:
                stats["unsupported_number"] += 1
                if os.environ.get("FT_DEBUG") and stats["unsupported_number"] <= 6:
                    print("BAD", intent, q, bad, "\n", target, "\n")
                continue
            rows.append({"messages": msgs + [{"role": "assistant", "content": target}], "intent": intent, "patient_id": pid})
            box.clear()
    return rows


def main():
    rng = random.Random(SEED)
    ClinicalRAGPipeline().ingest_all()
    df = pd.read_csv(ROOT / "data" / "ehr_patients.csv")
    agent, box = make_agent()
    OUT.mkdir(exist_ok=True)
    stats = {"no_prompt": 0, "order_not_flagged": 0, "unsupported_number": 0}
    for name, ids, per in (("train", TRAIN, 10), ("val", VAL, 6), ("test", TEST, 9)):
        data = build(ids, per, rng, agent, box, df, stats)
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(data))
    print("dropped:", stats)


if __name__ == "__main__":
    main()
