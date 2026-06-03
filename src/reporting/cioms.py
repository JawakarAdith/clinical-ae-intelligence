# src/reporting/cioms.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import os
from datetime import datetime
from loguru import logger
from typing import Dict, List, Optional
from dataclasses import dataclass

# ─────────────────────────────────────────────
# CIOMS DATA STRUCTURE
# ─────────────────────────────────────────────

@dataclass
class CIOMSReport:
    """
    Standard CIOMS Individual Case Safety Report structure.
    Based on CIOMS Form I international standard.

    Fields match regulatory submission requirements.
    """
    # Header
    report_id: str
    report_date: str
    report_type: str                    # initial / follow-up / final

    # Section A: Reaction Information
    reaction_term: str                  # MedDRA PT term
    reaction_onset: str
    reaction_outcome: str
    serious: bool
    seriousness_criteria: List[str]     # death / hospitalization / etc

    # Section B: Suspect Drug
    drug_name: str
    indication: str
    dose: str
    route: str
    action_taken: str

    # Section C: Patient Information
    patient_age: str
    patient_sex: str
    patient_weight: str
    patient_country: str

    # Section D: Signal Detection
    prr_value: float
    signal_level: str
    total_reports: int
    evidence_summary: str
    faithfulness_score: float

    # Section E: Reporter
    reporter_type: str
    source: str


# ─────────────────────────────────────────────
# CIOMS GENERATOR
# ─────────────────────────────────────────────

def generate_cioms_report(
    drug: str,
    reaction: str,
    signal_data: Dict,
    rag_evidence: Dict,
    patient_data: Dict = None
) -> CIOMSReport:
    """
    Generate CIOMS report from signal and evidence data.

    Combines:
    - PRR signal detection results
    - RAG pipeline evidence
    - Patient data if available

    Returns structured CIOMSReport object.
    """
    now = datetime.now()
    report_id = f"CIOMS-{now.strftime('%Y%m%d%H%M%S')}"

    # Extract signal info
    signal = signal_data.get("signal")
    prr    = signal.prr if signal else 0.0
    level  = signal.signal_level if signal else "unknown"
    cases  = signal.a if signal else 0

    # Extract patient info
    patient = patient_data or {}

    # Determine seriousness
    seriousness = []
    if level in ["strong", "moderate"]:
        seriousness.append("Requires regulatory attention")
    if prr >= 4:
        seriousness.append("Strong statistical signal")
    if cases >= 10:
        seriousness.append("Multiple confirmed cases")

    return CIOMSReport(
        report_id=report_id,
        report_date=now.strftime("%Y-%m-%d"),
        report_type="initial",

        reaction_term=reaction,
        reaction_onset="Unknown — retrospective analysis",
        reaction_outcome="Various — see evidence summary",
        serious=level in ["strong", "moderate"],
        seriousness_criteria=seriousness,

        drug_name=drug,
        indication="Various — see FAERS data",
        dose="Various — see FAERS data",
        route="Various — see FAERS data",
        action_taken="Under pharmacovigilance review",

        patient_age=patient.get("age", "Various"),
        patient_sex=patient.get("sex", "Various"),
        patient_weight=patient.get("weight", "Unknown"),
        patient_country=patient.get("country", "Multiple"),

        prr_value=prr,
        signal_level=level,
        total_reports=cases,
        evidence_summary=rag_evidence.get("safe_answer", ""),
        faithfulness_score=rag_evidence.get("score", 0.0),

        reporter_type="Automated Pharmacovigilance System",
        source="FDA FAERS Database"
    )


# ─────────────────────────────────────────────
# CIOMS FORMATTER
# Converts report object to readable text
# ─────────────────────────────────────────────

def format_cioms_report(report: CIOMSReport) -> str:
    """
    Format CIOMS report as structured text document.
    Ready for regulatory submission or PDF conversion.
    """
    seriousness_text = "\n".join([
        f"  [{i+1}] {s}"
        for i, s in enumerate(report.seriousness_criteria)
    ]) if report.seriousness_criteria else "  None identified"

    return f"""
╔══════════════════════════════════════════════════════════════╗
║         CIOMS INDIVIDUAL CASE SAFETY REPORT                  ║
║         International Reporting Standard Form I              ║
╚══════════════════════════════════════════════════════════════╝

REPORT IDENTIFICATION
─────────────────────────────────────────────────────────────
Report ID      : {report.report_id}
Report Date    : {report.report_date}
Report Type    : {report.report_type.upper()}
Data Source    : {report.source}
Reporter Type  : {report.reporter_type}

SECTION A — ADVERSE REACTION
─────────────────────────────────────────────────────────────
Reaction Term  : {report.reaction_term}
Reaction Onset : {report.reaction_onset}
Outcome        : {report.reaction_outcome}
Serious        : {'YES ⚠️' if report.serious else 'NO'}

Seriousness Criteria:
{seriousness_text}

SECTION B — SUSPECT DRUG
─────────────────────────────────────────────────────────────
Drug Name      : {report.drug_name}
Indication     : {report.indication}
Dose           : {report.dose}
Route          : {report.route}
Action Taken   : {report.action_taken}

SECTION C — PATIENT INFORMATION
─────────────────────────────────────────────────────────────
Age            : {report.patient_age}
Sex            : {report.patient_sex}
Weight         : {report.patient_weight}
Country        : {report.patient_country}

SECTION D — SIGNAL DETECTION ANALYSIS
─────────────────────────────────────────────────────────────
PRR Value      : {report.prr_value:.4f}
Signal Level   : {report.signal_level.upper()}
Total Cases    : {report.total_reports}
Evidence Score : {report.faithfulness_score:.2f} (faithfulness)

Signal Interpretation:
PRR of {report.prr_value:.2f} indicates this reaction is
{report.prr_value:.1f}x more likely to be reported with
{report.drug_name} than with other drugs in FAERS database.

SECTION E — EVIDENCE SUMMARY
─────────────────────────────────────────────────────────────
{report.evidence_summary}

SECTION F — REGULATORY RECOMMENDATION
─────────────────────────────────────────────────────────────
{'⚠️  REGULATORY ACTION RECOMMENDED' if report.serious else '✅  ROUTINE MONITORING RECOMMENDED'}

{'This signal meets criteria for expedited reporting (15-day rule).' if report.prr_value >= 4 else 'This signal requires standard periodic safety update report (PSUR).'}

Signal detected by automated pharmacovigilance system.
Human expert review required before submission.

─────────────────────────────────────────────────────────────
Generated by: Clinical AE Intelligence System
Methodology : PRR Signal Detection + RAG Evidence Retrieval
Validation  : NLI + LLM Faithfulness Gate
─────────────────────────────────────────────────────────────
"""


# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────

def save_cioms_report(
    report: CIOMSReport,
    formatted_text: str
) -> Path:
    """
    Save CIOMS report to disk.
    Creates reports directory if not exists.
    """
    reports_dir = Path("data/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{report.report_id}_{report.drug_name}_{report.reaction_term[:20]}.txt"
    filename = filename.replace(" ", "_").replace("/", "_")
    filepath = reports_dir / filename

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(formatted_text)

    logger.success(f"CIOMS report saved: {filepath}")
    return filepath


# ─────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────

def run_cioms_generation(
    drug: str,
    reaction: str
) -> Dict:
    """
    Complete CIOMS report generation pipeline.

    1. Run signal detection (PRR)
    2. Get RAG evidence
    3. Generate CIOMS report
    4. Format and save

    Called by:
    - Streamlit UI
    - MCP tools
    """
    logger.info(f"Generating CIOMS report: {drug} + {reaction}")

    # Step 1 — Signal detection
    from src.signal_detection.prr import run_signal_detection
    signal_result = run_signal_detection(drug=drug, reaction=reaction)

    # Step 2 — RAG evidence
    from src.evaluation.ragas_eval import run_rag_with_safety_gate
    rag_result = run_rag_with_safety_gate(
        f"What is the evidence for {drug} causing {reaction}?"
    )

    # Step 3 — Generate report
    report = generate_cioms_report(
        drug=drug,
        reaction=reaction,
        signal_data=signal_result,
        rag_evidence=rag_result
    )

    # Step 4 — Format and save
    formatted = format_cioms_report(report)
    filepath  = save_cioms_report(report, formatted)

    return {
        "report": report,
        "formatted": formatted,
        "filepath": str(filepath),
        "drug": drug,
        "reaction": reaction,
        "prr": report.prr_value,
        "signal_level": report.signal_level,
        "serious": report.serious
    }


# ─────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("\n=== Generating CIOMS Report ===")
    print("Drug: ACETAMINOPHEN")
    print("Reaction: Acute hepatic failure")
    print("Please wait...\n")

    result = run_cioms_generation(
        drug="ACETAMINOPHEN",
        reaction="Acute hepatic failure"
    )

    print(result["formatted"])
    print(f"\nReport saved to: {result['filepath']}")
    print(f"PRR: {result['prr']}")
    print(f"Signal level: {result['signal_level']}")
    print(f"Serious: {result['serious']}")