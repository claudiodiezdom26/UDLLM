"""
Data Generator for 30-Day Hospital Readmission Predictive & Assistant System.
Generates:
1. Structured tabular EHR dataset (CSV) with realistic clinical features and 30-day readmission labels.
2. Unstructured clinical discharge summaries (Text files with semantic clinical sections).
3. Evidence-based clinical post-discharge transition guidelines.
"""

import os
import random
import json
import csv
from pathlib import Path

# Fix random seed for reproducibility
random.seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
NOTES_DIR = DATA_DIR / "clinical_notes"
GUIDELINES_DIR = DATA_DIR / "guidelines"

def ensure_directories():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    GUIDELINES_DIR.mkdir(parents=True, exist_ok=True)

def generate_tabular_patients(num_patients=200):
    """
    Generates tabular EHR data modeled after MIMIC-IV / Diabetes-130 dataset distributions.
    Target readmission is correlated with high-risk clinical factors (polypharmacy,
    elevated creatinine/BUN, frequent emergency visits, high CCI).
    """
    patients = []
    
    first_names = ["James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael", "Linda", 
                   "William", "Elizabeth", "David", "Barbara", "Richard", "Susan", "Joseph", "Jessica",
                   "Carlos", "Maria", "Ahmed", "Fatima", "Chen", "Wei", "Elena", "Dmitri"]
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
                  "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas"]

    for i in range(1, num_patients + 1):
        patient_id = f"P{1000 + i}"
        name = f"{random.choice(first_names)} {random.choice(last_names)}"
        age = random.randint(38, 88)
        gender = random.choice(["Male", "Female"])
        los = random.choices([2, 3, 4, 5, 6, 7, 10, 14], weights=[0.25, 0.25, 0.2, 0.15, 0.08, 0.04, 0.02, 0.01])[0]
        prior_admissions_12m = random.choices([0, 1, 2, 3, 4], weights=[0.55, 0.25, 0.12, 0.05, 0.03])[0]
        emergency_visits_12m = random.choices([0, 1, 2, 3, 5], weights=[0.60, 0.22, 0.10, 0.05, 0.03])[0]
        num_medications = random.randint(4, 22)
        charlson_cci = random.choices([0, 1, 2, 3, 4, 5, 6], weights=[0.2, 0.3, 0.2, 0.15, 0.08, 0.05, 0.02])[0]
        
        # Clinical labs
        discharge_creatinine = round(random.uniform(0.7, 3.2), 2)
        discharge_bun = round(random.uniform(10.0, 48.0), 1)
        discharge_hemoglobin = round(random.uniform(8.5, 15.5), 1)
        discharge_glucose = round(random.uniform(85.0, 240.0), 1)
        discharge_sodium = round(random.uniform(132.0, 144.0), 1)
        
        # High risk flags
        has_insulin = 1 if (discharge_glucose > 160 or random.random() < 0.25) else 0
        has_anticoagulant = 1 if (age > 65 and random.random() < 0.35) else 0
        polypharmacy = 1 if num_medications >= 12 else 0
        
        # Latent risk score calculation
        risk_score = (
            -2.8
            + 0.025 * (age - 50)
            + 0.15 * los
            + 0.55 * prior_admissions_12m
            + 0.65 * emergency_visits_12m
            + 0.08 * num_medications
            + 0.35 * charlson_cci
            + 0.45 * (1 if discharge_creatinine > 1.6 else 0)
            + 0.40 * (1 if discharge_bun > 28.0 else 0)
            + 0.50 * (1 if discharge_hemoglobin < 10.0 else 0)
            + 0.40 * has_insulin
            + 0.35 * polypharmacy
        )
        
        # Logistic probability
        import math
        prob_readmission = 1.0 / (1.0 + math.exp(-risk_score))
        readmitted_30d = 1 if random.random() < prob_readmission else 0
        
        # Primary Diagnosis
        diagnoses = [
            "Type 2 Diabetes with Hyperglycemia",
            "Congestive Heart Failure (NYHA Class III)",
            "Acute Exacerbation of COPD",
            "Hypertensive Urgency and Chronic Kidney Disease Stage 3",
            "Community-Acquired Pneumonia",
            "Atrial Fibrillation with Rapid Ventricular Response",
            "Post-Percutaneous Coronary Intervention (PCI) for NSTEMI"
        ]
        primary_diagnosis = random.choice(diagnoses)

        patients.append({
            "patient_id": patient_id,
            "name": name,
            "age": age,
            "gender": gender,
            "primary_diagnosis": primary_diagnosis,
            "length_of_stay": los,
            "prior_admissions_12m": prior_admissions_12m,
            "emergency_visits_12m": emergency_visits_12m,
            "num_medications": num_medications,
            "charlson_cci": charlson_cci,
            "discharge_creatinine": discharge_creatinine,
            "discharge_bun": discharge_bun,
            "discharge_hemoglobin": discharge_hemoglobin,
            "discharge_glucose": discharge_glucose,
            "discharge_sodium": discharge_sodium,
            "has_insulin": has_insulin,
            "has_anticoagulant": has_anticoagulant,
            "polypharmacy": polypharmacy,
            "readmitted_30d": readmitted_30d
        })

    # Save to CSV
    csv_path = DATA_DIR / "ehr_patients.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(patients[0].keys()))
        writer.writeheader()
        writer.writerows(patients)
    print(f"Generated {len(patients)} patient EHR records -> {csv_path}")
    return patients

def generate_clinical_notes(patients):
    """
    Generates structured discharge summaries with clear semantic clinical sections.
    Sections:
    - ## Reason for Admission
    - ## Hospital Course
    - ## Discharge Labs and Trends
    - ## Discharge Medications
    - ## Follow-up Plan and Red Flags
    """
    for p in patients:
        pid = p["patient_id"]
        note_content = f"""PATIENT DISCHARGE SUMMARY
=========================
Patient ID: {pid}
Patient Name: {p['name']}
Age: {p['age']} | Gender: {p['gender']}
Primary Diagnosis: {p['primary_diagnosis']}
Length of Stay: {p['length_of_stay']} days
Prior Admissions (Past 12M): {p['prior_admissions_12m']} | Prior ED Visits: {p['emergency_visits_12m']}

## Reason for Admission
The patient is a {p['age']}-year-old {p['gender'].lower()} admitted via the emergency department presenting with acute symptomatic progression of {p['primary_diagnosis'].lower()}. Patient reported marked fatigue, dyspnea on exertion, and poor compliance with outpatient treatment due to financial and transportation constraints.

## Hospital Course
During the {p['length_of_stay']}-day hospitalization, patient was managed on the telemetry service. Intravenous stabilization was initiated promptly. Serial clinical assessments demonstrated gradual hemodynamic stabilization. Medical therapy was intensified with close monitoring of renal parameters and glycemic control. Case management completed a social work assessment evaluating home environment and family support.

## Discharge Labs and Trends
At discharge, laboratory evaluation demonstrated:
- Serum Creatinine: {p['discharge_creatinine']} mg/dL (Baseline normal: 0.7-1.2 mg/dL)
- Blood Urea Nitrogen (BUN): {p['discharge_bun']} mg/dL (Normal: 7-20 mg/dL)
- Hemoglobin: {p['discharge_hemoglobin']} g/dL (Normal: 12.0-16.0 g/dL)
- Fasting Blood Glucose: {p['discharge_glucose']} mg/dL
- Serum Sodium: {p['discharge_sodium']} mEq/L
Laboratory trend note: {'Renal parameters remain mildly elevated above baseline, requiring outpatient re-check within 5 days.' if p['discharge_creatinine'] > 1.5 else 'Electrolytes and renal panel stable at discharge.'}

## Discharge Medications
Total discharge medication count: {p['num_medications']} active prescriptions.
Prescribed regimen includes:
- {'Insulin Glargine 20 units subcutaneous qPM with sliding scale lispro.' if p['has_insulin'] else 'Metformin 850mg PO BID with meals.'}
- {'Apixaban (Eliquis) 5mg PO BID with strict adherence monitoring.' if p['has_anticoagulant'] else 'Aspirin 81mg PO daily.'}
- Lisinopril 20mg PO daily for cardioprotection.
- Atorvastatin 40mg PO qHS.
- Furosemide 40mg PO daily (monitor daily weights).
Reconciliation note: Significant polypharmacy risk identified ({p['num_medications']} medications). High risk of medication non-adherence and adverse drug events.

## Follow-up Plan and Red Flags
1. Primary Care Follow-up: Schedule mandatory post-discharge outpatient clinic visit within 7 days.
2. Laboratory Re-check: Repeat BUN, Creatinine, and electrolytes within 5-7 days.
3. Patient Education: Educate patient on warning signs including shortness of breath, sudden weight gain (>3 lbs in 24 hours), or severe hypoglycemia.
4. Social Support: Home health nursing referral recommended for medication reconciliation and blood pressure checks.
"""
        note_file = NOTES_DIR / f"{pid}_discharge_summary.txt"
        with open(note_file, "w", encoding="utf-8") as f:
            f.write(note_content)

    print(f"Generated {len(patients)} clinical discharge summaries -> {NOTES_DIR}")

def generate_clinical_guidelines():
    """
    Generates reference post-discharge clinical guidelines for RAG lookup.
    """
    guidelines = {
        "heart_failure_post_discharge.txt": """EVIDENCE-BASED GUIDELINE: HEART FAILURE POST-DISCHARGE TRANSITION (AHA/ACC/HFSA)
Topic: Congestive Heart Failure (CHF) Readmission Prevention
Target Population: Patients discharged following acute decompensated heart failure hospitalization.

Key Recommendations:
1. Early Follow-up Timing: An outpatient clinical evaluation must be scheduled within 7 to 10 days of hospital discharge. High-risk patients (elevated BNP, BUN > 30, discharge creatinine > 1.8) require contact within 48 to 72 hours.
2. Medication Optimization: Guideline-Directed Medical Therapy (GDMT) including Quadruple Therapy:
   - SGLT2 inhibitor (Dapagliflozin or Empagliflozin)
   - Beta-blocker (Carvedilol, Metoprolol Succinate, or Bisoprolol)
   - ARNI (Sacubitril/Valsartan) or ACEi/ARB
   - Mineralocorticoid Receptor Antagonist (Spironolactone or Eplerenone)
3. Fluid and Weight Monitoring: Instruct patient to record daily morning weights after voiding. Report weight gain of >3 lbs in 1 day or >5 lbs in 1 week.
4. Laboratory Surveillance: Re-check renal panel (BUN, Creatinine, Potassium) 7-14 days after discharge or after any titration of diuretics/ARNI.
5. High-Risk Indicators: 30-day readmission risk spikes with prior emergency visits in 12 months, discharge creatinine > 2.0, or ejection fraction < 30%.
""",
        "diabetes_hyperglycemia_transition.txt": """EVIDENCE-BASED GUIDELINE: DIABETES DISCHARGE & RECOVERY PROTOCOL (ADA STANDARDS)
Topic: Type 2 Diabetes Glycemic Control and Readmission Avoidance
Target Population: Inpatients with hyperglycemia, diabetes-related admissions, or discharge insulin initiation.

Key Recommendations:
1. Medication Reconciliation: Discontinue sliding scale insulin monotherapy prior to discharge. Establish a basal-bolus regimen or oral agent combination tailored to discharge HbA1c.
2. Blood Glucose Monitoring: Patients initiated on insulin require continuous glucose monitoring (CGM) or fingerstick glucometry at least BID (fasting and pre-dinner).
3. Early Contact: Transition-of-care telephonic follow-up within 72 hours post-discharge to review insulin administration technique and hypoglycemia episodes.
4. Red Flag Symptoms: Fasting glucose > 250 mg/dL or any episode of symptomatic hypoglycemia (< 70 mg/dL) necessitates urgent clinical adjustment.
5. High-Risk Risk Drivers: Patients with polypharmacy (>10 medications), age > 65, or chronic kidney disease (eGFR < 45) have 3x higher 30-day readmission rates.
""",
        "copd_exacerbation_protocol.txt": """EVIDENCE-BASED GUIDELINE: COPD POST-EXACERBATION CARE BUNDLE (GOLD GUIDELINES)
Topic: Chronic Obstructive Pulmonary Disease Discharge Strategy
Target Population: Patients hospitalized for acute exacerbation of COPD.

Key Recommendations:
1. Inhaler Technique Verification: Direct pharmacist or respiratory therapy teach-back of maintenance inhaler technique prior to discharge.
2. Systemic Corticosteroid Duration: Limit oral prednisone to 5-7 days (40mg daily) to prevent steroid-induced adverse events and glycemic destabilization.
3. Early Follow-up: Clinical follow-up within 7 to 14 days post-discharge. Confirm spirometry baseline and oxygen therapy requirements if room air SaO2 < 88%.
4. Smoking Cessation & Pulmonary Rehab: Referral to outpatient pulmonary rehabilitation reduces 30-day readmission by up to 35%.
""",
        "polypharmacy_adverse_drug_events.txt": """EVIDENCE-BASED GUIDELINE: POLYPHARMACY AND HIGH-RISK MEDICATION RECONCILIATION
Topic: Medication Safety and Adverse Event Prevention in Post-Acute Transition
Target Population: Adult inpatients discharged on 10 or more medications or high-risk classes (anticoagulants, insulin, opioids).

Key Recommendations:
1. Deprescribing Audit: Review and deprescribe non-essential medications (e.g., long-term PPIs, sedating antihistamines, redundant vitamins).
2. Anticoagulant Protocol: Discharge on DOACs (Apixaban, Rivaroxaban) requires verification of renal dosing (Creatinine Clearance) and explicit patient counseling on bleeding risks.
3. Pill Organizer & Home Health: For patients aged >=70 with polypharmacy, order 30 days of home health nurse visits for medication blister pack set up and adherence checks.
4. Clinician Confirmation: Any initiation or discontinuation of anticoagulant or glycemic therapies requires attending physician explicit sign-off.
"""
    }

    for filename, content in guidelines.items():
        g_file = GUIDELINES_DIR / filename
        with open(g_file, "w", encoding="utf-8") as f:
            f.write(content)
            
    print(f"Generated {len(guidelines)} evidence-based clinical guidelines -> {GUIDELINES_DIR}")

def main():
    ensure_directories()
    patients = generate_tabular_patients(num_patients=200)
    generate_clinical_notes(patients)
    generate_clinical_guidelines()
    print("All synthetic datasets, discharge notes, and guidelines successfully initialized.")

if __name__ == "__main__":
    main()
