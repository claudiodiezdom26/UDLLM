"""
Interactive Clinical Dashboard & Decision Support Interface
30-Day Hospital Readmission Predictive & Assistant System

Supports:
1. Direct web server execution: `python app.py` (hosts a modern, interactive web dashboard on http://localhost:8501).
2. Streamlit execution: `streamlit run app.py` (if Streamlit is installed).
"""

import sys
import os
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.ml_model import ReadmissionPredictor
from src.rag_pipeline import ClinicalRAGPipeline
from src.agent import ClinicalReadmissionAgent

# Check if running under Streamlit
def is_streamlit_running():
    try:
        import streamlit as st
        # If running via `streamlit run`, st._is_running_with_streamlit is true
        return True if hasattr(st, "_is_running_with_streamlit") and st._is_running_with_streamlit else False
    except Exception:
        return False

# ==========================================================
# 1. STREAMLIT INTERFACE (When run via `streamlit run app.py`)
# ==========================================================
def run_streamlit_app():
    import streamlit as st
    st.set_page_config(page_title="Hospital Readmission Assistant", layout="wide", page_icon="🏥")

    st.title("🏥 30-Day Hospital Readmission Predictive & Assistant System")
    st.caption("On-Premise Clinical Decision Support System: XGBoost + TreeSHAP + Corrective Agentic RAG")

    predictor = ReadmissionPredictor()
    predictor.load_saved_model()
    agent = ClinicalReadmissionAgent()

    # Load patients
    df = predictor.load_data()
    patient_ids = df["patient_id"].tolist()

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("📋 Patient Selection & Risk Analysis")
        selected_pid = st.selectbox("Select Patient ID:", patient_ids, index=0)
        patient_row = df[df["patient_id"] == selected_pid].iloc[0].to_dict()

        st.markdown(f"**Name:** {patient_row.get('name')} | **Age:** {patient_row.get('age')} | **Gender:** {patient_row.get('gender')}")
        st.markdown(f"**Primary Diagnosis:** `{patient_row.get('primary_diagnosis')}`")
        st.markdown(f"**Length of Stay:** {patient_row.get('length_of_stay')} days | **CCI Score:** {patient_row.get('charlson_cci')}")

        # Predict
        res = predictor.predict_patient(selected_pid)
        risk_pct = res["risk_percentage"]
        risk_lvl = res["risk_level"]
        score = res["readmission_risk_score"]

        color = "red" if "High" in risk_lvl else ("orange" if "Moderate" in risk_lvl else "green")
        st.markdown(f"### Readmission Risk: :{color}[{risk_pct} ({risk_lvl})]")
        st.progress(score)

        st.subheader("🔍 Top 3 SHAP Risk Drivers")
        for f in res["top_3_shap_factors"]:
            st.info(f"**{f['feature']}**: {f['description']} (SHAP Impact: `{f['shap_impact']:+.2f}`)")

    with col2:
        st.subheader("💬 Clinical Assistant & Evidence RAG")
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_input = st.chat_input("Ask about readmission risks, medications, lab trends, or guidelines...")
        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing patient EHR, SHAP attributions, and clinical notes..."):
                    agent_state = agent.execute_workflow(user_input, patient_id=selected_pid)
                    reply = agent_state["synthesis"]
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})

# ==========================================================
# 2. STANDALONE WEB APPLICATION (Python Standard Library HTTP)
# ==========================================================
def run_standalone_web_app(port=8501):
    import http.server
    import socketserver
    import urllib.parse

    predictor = ReadmissionPredictor()
    predictor.load_saved_model()
    agent = ClinicalReadmissionAgent()
    df = predictor.load_data()
    patient_ids = df["patient_id"].tolist()

    HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>30-Day Hospital Readmission Assistant</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
</head>
<body class="bg-slate-50 font-sans text-slate-800">
    <header class="bg-indigo-900 text-white shadow-md p-4">
        <div class="max-w-7xl mx-auto flex justify-between items-center">
            <div class="flex items-center space-x-3">
                <i class="fa-solid fa-hospital-user text-2xl text-indigo-300"></i>
                <h1 class="text-xl font-bold">30-Day Readmission Predictive & Assistant System</h1>
            </div>
            <span class="bg-indigo-800 text-xs px-3 py-1 rounded-full border border-indigo-700">CRAG + XGBoost + SHAP</span>
        </div>
    </header>

    <main class="max-w-7xl mx-auto p-6 grid grid-cols-1 md:grid-cols-3 gap-6">
        <!-- Patient Selector & Metrics Card -->
        <div class="bg-white p-6 rounded-xl shadow-sm border border-slate-200">
            <h2 class="text-lg font-bold text-slate-900 mb-4 flex items-center">
                <i class="fa-solid fa-user-doctor mr-2 text-indigo-600"></i> Patient Selector
            </h2>
            <div class="mb-4">
                <label class="block text-xs font-semibold uppercase text-slate-500 mb-1">Select Patient ID</label>
                <select id="patientSelect" class="w-full border border-slate-300 rounded-lg p-2.5 bg-slate-50 text-sm focus:ring-2 focus:ring-indigo-500" onchange="loadPatient()">
                    PATIENT_OPTIONS
                </select>
            </div>

            <div id="patientDetails" class="space-y-3 border-t border-slate-100 pt-3 text-sm">
                <!-- Dynamically populated -->
            </div>

            <div class="mt-6 border-t border-slate-100 pt-4">
                <h3 class="text-sm font-bold text-slate-700 uppercase mb-2">Readmission Risk Score</h3>
                <div id="riskGauge" class="p-4 rounded-lg bg-slate-100 text-center">
                    <div id="riskPercent" class="text-3xl font-extrabold text-slate-800">--%</div>
                    <div id="riskLevel" class="text-xs uppercase font-bold tracking-wider text-slate-500 mt-1">Analyzing...</div>
                </div>
            </div>

            <div class="mt-6 border-t border-slate-100 pt-4">
                <h3 class="text-sm font-bold text-slate-700 uppercase mb-2">Top 3 SHAP Risk Drivers</h3>
                <div id="shapFactors" class="space-y-2 text-xs">
                    <!-- Dynamically populated -->
                </div>
            </div>
        </div>

        <!-- Conversational Clinical Assistant Card -->
        <div class="md:col-span-2 bg-white p-6 rounded-xl shadow-sm border border-slate-200 flex flex-col h-[750px]">
            <h2 class="text-lg font-bold text-slate-900 mb-2 flex items-center">
                <i class="fa-solid fa-robot mr-2 text-indigo-600"></i> Clinical Decision Support Assistant
            </h2>
            <p class="text-xs text-slate-500 mb-4">Ask questions regarding discharge medications, renal/lab stability, post-discharge guidelines, or order safety checks.</p>

            <div id="chatHistory" class="flex-1 overflow-y-auto space-y-4 p-4 bg-slate-50 rounded-lg border border-slate-100">
                <div class="bg-white p-3.5 rounded-lg border border-slate-200 shadow-sm text-sm">
                    <span class="font-bold text-indigo-700">Assistant:</span>
                    <p class="mt-1">Hello, Doctor. I am connected to the on-premise EHR database and clinical guidelines. Select a patient or ask a question below.</p>
                </div>
            </div>

            <!-- Pre-canned Prompts -->
            <div class="flex flex-wrap gap-1.5 my-3">
                <button onclick="askPrompt('Why is this patient classified at risk for 30-day readmission?')" class="text-xs bg-indigo-50 hover:bg-indigo-100 text-indigo-700 px-2.5 py-1 rounded-full border border-indigo-200">Why at risk?</button>
                <button onclick="askPrompt('What discharge medications were prescribed and are there polypharmacy concerns?')" class="text-xs bg-indigo-50 hover:bg-indigo-100 text-indigo-700 px-2.5 py-1 rounded-full border border-indigo-200">Discharge Meds</button>
                <button onclick="askPrompt('What post-discharge transition guidelines apply to this diagnosis?')" class="text-xs bg-indigo-50 hover:bg-indigo-100 text-indigo-700 px-2.5 py-1 rounded-full border border-indigo-200">Guidelines</button>
                <button onclick="askPrompt('Order home health nursing and adjust insulin dosage.')" class="text-xs bg-amber-50 hover:bg-amber-100 text-amber-700 px-2.5 py-1 rounded-full border border-amber-200">Test HITL Safety Gate</button>
            </div>

            <form id="chatForm" onsubmit="sendMessage(event)" class="flex gap-2">
                <input id="chatInput" type="text" placeholder="Type clinical question or request..." class="flex-1 border border-slate-300 rounded-lg p-2.5 text-sm focus:ring-2 focus:ring-indigo-500" required>
                <button type="submit" class="bg-indigo-600 hover:bg-indigo-700 text-white font-semibold px-5 py-2.5 rounded-lg text-sm transition">Send</button>
            </form>
        </div>
    </main>

    <script>
        let currentPatientId = 'P1001';

        async function loadPatient() {
            currentPatientId = document.getElementById('patientSelect').value;
            const res = await fetch('/api/patient?id=' + currentPatientId);
            const data = await res.json();

            // Populate details
            const p = data.details;
            document.getElementById('patientDetails').innerHTML = `
                <div><span class="text-slate-400">Name:</span> <strong class="text-slate-800">${p.name}</strong> (${p.age} y/o ${p.gender})</div>
                <div><span class="text-slate-400">Diagnosis:</span> <strong class="text-slate-800">${p.primary_diagnosis}</strong></div>
                <div><span class="text-slate-400">Stay:</span> ${p.length_of_stay} days | <span class="text-slate-400">CCI Index:</span> ${p.charlson_cci}</div>
                <div><span class="text-slate-400">Prior Admissions (12M):</span> ${p.prior_admissions_12m} | <span class="text-slate-400">ED Visits:</span> ${p.emergency_visits_12m}</div>
            `;

            // Populate Risk
            const r = data.risk;
            const gauge = document.getElementById('riskGauge');
            document.getElementById('riskPercent').innerText = r.risk_percentage;
            document.getElementById('riskLevel').innerText = r.risk_level;

            if (r.risk_level === 'High Risk') {
                gauge.className = 'p-4 rounded-lg bg-red-50 border border-red-200 text-center text-red-700';
            } else if (r.risk_level === 'Moderate Risk') {
                gauge.className = 'p-4 rounded-lg bg-amber-50 border border-amber-200 text-center text-amber-700';
            } else {
                gauge.className = 'p-4 rounded-lg bg-emerald-50 border border-emerald-200 text-center text-emerald-700';
            }

            // Populate SHAP
            let shapHtml = '';
            r.top_3_shap_factors.forEach(f => {
                shapHtml += `
                    <div class="p-2.5 rounded bg-slate-50 border border-slate-200">
                        <div class="font-bold text-slate-800">${f.feature} <span class="text-indigo-600">(${f.shap_impact > 0 ? '+' : ''}${f.shap_impact})</span></div>
                        <div class="text-slate-600 mt-0.5">${f.description}</div>
                    </div>
                `;
            });
            document.getElementById('shapFactors').innerHTML = shapHtml;
        }

        function askPrompt(text) {
            document.getElementById('chatInput').value = text;
            sendMessage(new Event('submit'));
        }

        async function sendMessage(e) {
            if (e) e.preventDefault();
            const input = document.getElementById('chatInput');
            const query = input.value.trim();
            if (!query) return;

            const chatHistory = document.getElementById('chatHistory');
            // Append user msg
            chatHistory.innerHTML += `
                <div class="bg-indigo-50 p-3 rounded-lg border border-indigo-100 text-sm ml-6">
                    <span class="font-bold text-indigo-900">Clinician:</span>
                    <p class="mt-1">${query}</p>
                </div>
            `;
            input.value = '';
            chatHistory.scrollTop = chatHistory.scrollHeight;

            // Loading indicator
            const loadingId = 'loading-' + Date.now();
            chatHistory.innerHTML += `
                <div id="${loadingId}" class="bg-white p-3 rounded-lg border border-slate-200 text-sm text-slate-400 italic">
                    <i class="fa-solid fa-spinner fa-spin mr-2"></i> Agent retrieving EHR records, SHAP factors, and clinical guidelines...
                </div>
            `;
            chatHistory.scrollTop = chatHistory.scrollHeight;

            const res = await fetch('/api/ask', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({query: query, patient_id: currentPatientId})
            });
            const result = await res.json();
            document.getElementById(loadingId).remove();

            // Render Markdown-ish response
            const esc = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
            const inline = (t) => esc(t)
                .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                .replace(/`([^`]+)`/g, '<code class="bg-slate-100 px-1 py-0.5 rounded text-xs">$1</code>');
            let formatted = '';
            let inList = false;
            for (const raw of result.synthesis.split('\n')) {
                const line = raw.trim();
                const bullet = line.match(/^[-*\u2022]\s+(.*)$/);
                if (bullet) {
                    if (!inList) { formatted += '<ul class="list-disc ml-5 space-y-0.5">'; inList = true; }
                    formatted += '<li>' + inline(bullet[1]) + '</li>';
                    continue;
                }
                if (inList) { formatted += '</ul>'; inList = false; }
                if (!line) continue;
                const head = line.match(/^#{1,4}\s+(.*)$/);
                if (head) {
                    formatted += '<h4 class="font-bold text-slate-800 text-sm mt-3 mb-1">' + inline(head[1]) + '</h4>';
                } else if (/^>\s*\[!IMPORTANT\]\s*$/.test(line)) {
                    continue;
                } else if (line.startsWith('>')) {
                    formatted += '<div class="bg-amber-50 border-l-4 border-amber-500 p-2.5 text-xs text-amber-800 my-2 font-semibold">' + inline(line.replace(/^>\s*(\[!IMPORTANT\])?\s*/, '')) + '</div>';
                } else if (/^Answer written by:/.test(line)) {
                    formatted += '<p class="text-xs text-slate-400 mt-2">' + inline(line) + '</p>';
                } else {
                    formatted += '<p>' + inline(line) + '</p>';
                }
            }
            if (inList) formatted += '</ul>';

            chatHistory.innerHTML += `
                <div class="bg-white p-3.5 rounded-lg border border-slate-200 shadow-sm text-sm">
                    <span class="font-bold text-indigo-700">Assistant:</span>
                    <div class="mt-1 leading-relaxed text-slate-700 space-y-1">${formatted}</div>
                </div>
            `;
            chatHistory.scrollTop = chatHistory.scrollHeight;
        }

        window.onload = loadPatient;
    </script>
</body>
</html>
"""

    options_html = "\n".join([f'<option value="{pid}">{pid}</option>' for pid in patient_ids])
    rendered_html = HTML_TEMPLATE.replace("PATIENT_OPTIONS", options_html)

    class ClinicalDashboardHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/index.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(rendered_html.encode("utf-8"))
            elif parsed.path == "/api/patient":
                params = urllib.parse.parse_qs(parsed.query)
                pid = params.get("id", ["P1001"])[0]
                row = df[df["patient_id"] == pid]
                p_dict = row.iloc[0].to_dict() if not row.empty else {}
                risk_res = predictor.predict_patient(pid)

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"details": p_dict, "risk": risk_res}).encode("utf-8"))
            else:
                self.send_error(404)

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/ask":
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                query = body.get("query", "")
                pid = body.get("patient_id", "P1001")

                state = agent.execute_workflow(query, patient_id=pid)

                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({
                        "synthesis": state["synthesis"],
                        "selected_tools": state["selected_tools"],
                        "requires_approval": state["requires_human_approval"],
                        "status": state["approval_status"]
                    }).encode("utf-8"))
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the browser tab was reloaded or closed while the model was still writing
            else:
                self.send_error(404)

        def log_message(self, format, *args):
            return # suppress default noisy console logs

    print(f"\n=======================================================")
    print(f"🏥 Clinical Decision Support Dashboard is Live!")
    print(f"👉 Open in browser: http://localhost:{port}")
    print(f"=======================================================\n")
    with socketserver.ThreadingTCPServer(("", port), ClinicalDashboardHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard server stopped.")

if __name__ == "__main__":
    if is_streamlit_running():
        run_streamlit_app()
    else:
        run_standalone_web_app(port=8501)
