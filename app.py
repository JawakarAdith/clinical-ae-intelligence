# app.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import pandas as pd
import json
from datetime import datetime

# ─────────────────────────────────────────────
# PAGE CONFIG
# Must be first Streamlit command
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Clinical AE Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# LOAD RESOURCES ONCE
# st.cache_resource keeps in memory
# never reloads on user interaction
# ─────────────────────────────────────────────

@st.cache_resource
def load_pipeline():
    """
    Load RAG pipeline once.
    Stays in memory for entire session.
    ChromaDB loads index into RAM once.
    Embedding model loads once.
    """
    from src.evaluation.ragas_eval import run_rag_with_safety_gate
    from src.signal_detection.prr import run_signal_detection
    return run_rag_with_safety_gate, run_signal_detection


# Load pipeline
run_rag_with_safety_gate, run_signal_detection = load_pipeline()

# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────

from src.ui.components import (
    show_header,
    show_signal_badge,
    show_safety_gate_status,
    show_signal_table
)

with st.sidebar:
    st.image("https://img.icons8.com/color/96/microscope.png", width=80)
    st.title("Navigation")
    page = st.radio(
        "Select Page",
        [
            "🔍 Signal Detection",
            "💬 Evidence Search",
            "📋 Summary Report",
            "🚩 Review Queue"
        ]
    )
    st.divider()
    st.caption("Data Source: FDA FAERS 2023 Q4")
    st.caption("Model: llama-3.1-8b-instant")
    st.caption("Embeddings: all-MiniLM-L6-v2")


# ─────────────────────────────────────────────
# PAGE 1: SIGNAL DETECTION
# ─────────────────────────────────────────────

if page == "🔍 Signal Detection":
    show_header()
    st.subheader("Drug Safety Signal Detection")
    st.write("Detect safety signals using Proportional Reporting Ratio (PRR)")

    col1, col2 = st.columns(2)

    with col1:
        drug = st.text_input(
            "Drug Name",
            placeholder="e.g. ACETAMINOPHEN",
            help="Enter drug name as it appears in FAERS"
        )

    with col2:
        reaction = st.text_input(
            "Reaction (optional)",
            placeholder="e.g. Acute hepatic failure",
            help="Leave empty to scan all reactions"
        )

    top_n = st.slider(
        "Top reactions to scan",
        min_value=5,
        max_value=50,
        value=20
    )

    if st.button("🔍 Detect Signals", type="primary"):
        if not drug:
            st.warning("Please enter a drug name")
        else:
            with st.spinner(f"Scanning {drug} for safety signals..."):
                result = run_signal_detection(
                    drug=drug,
                    reaction=reaction if reaction else None,
                    top_n_drugs=20
                )

            # Show results
            if result["mode"] == "single":
                signal = result.get("signal")
                if signal:
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        show_signal_badge(signal.signal_level, signal.prr)
                    with col2:
                        st.metric("Cases", signal.a)
                    with col3:
                        st.metric("Total Drug Reports", signal.b)

                    if signal.is_signal:
                        st.error(f"⚠️ SIGNAL DETECTED: {drug} + {reaction}")

                        # Offer to flag for review
                        if st.button("🚩 Flag for Review"):
                            queue_file = Path("data/review_queue.json")
                            queue = []
                            if queue_file.exists():
                                with open(queue_file) as f:
                                    queue = json.load(f)
                            queue.append({
                                "id": f"REV-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                                "drug": drug,
                                "reaction": reaction,
                                "prr": signal.prr,
                                "signal_level": signal.signal_level,
                                "reason": "Flagged from UI",
                                "priority": "high" if signal.signal_level == "strong" else "medium",
                                "status": "pending",
                                "flagged_at": datetime.now().isoformat()
                            })
                            with open(queue_file, "w") as f:
                                json.dump(queue, f, indent=2)
                            st.success("Signal flagged for review!")
                    else:
                        st.success(f"No signal detected for {drug} + {reaction}")

            else:
                # Drug scan or top signals
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "Total Signals",
                        result["total_signals"]
                    )
                with col2:
                    st.metric(
                        "Strong Signals",
                        result["strong_signals"],
                        delta="requires review" if result["strong_signals"] > 0 else None
                    )

                if not result["dataframe"].empty:
                    st.subheader("Detected Signals")
                    show_signal_table(result["dataframe"])

                    # Flag all strong signals
                    strong_df = result["dataframe"][
                        result["dataframe"]["Signal Level"] == "strong"
                    ]
                    if not strong_df.empty:
                        st.warning(f"⚠️ {len(strong_df)} strong signals require review")
                        if st.button("🚩 Flag All Strong Signals"):
                            queue_file = Path("data/review_queue.json")
                            queue = []
                            if queue_file.exists():
                                with open(queue_file) as f:
                                    queue = json.load(f)
                            for _, row in strong_df.iterrows():
                                queue.append({
                                    "id": f"REV-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                                    "drug": row["Drug"],
                                    "reaction": row["Reaction"],
                                    "prr": row["PRR"],
                                    "signal_level": row["Signal Level"],
                                    "reason": "Auto flagged — strong signal",
                                    "priority": "high",
                                    "status": "pending",
                                    "flagged_at": datetime.now().isoformat()
                                })
                            with open(queue_file, "w") as f:
                                json.dump(queue, f, indent=2)
                            st.success(f"Flagged {len(strong_df)} signals!")


# ─────────────────────────────────────────────
# PAGE 2: EVIDENCE SEARCH
# ─────────────────────────────────────────────

elif page == "💬 Evidence Search":
    show_header()
    st.subheader("Evidence Search")
    st.write("Ask any question about drug safety using RAG pipeline")

    query = st.text_area(
        "Your Question",
        placeholder="e.g. What are the safety signals for acetaminophen?",
        height=100
    )

    col1, col2 = st.columns(2)
    with col1:
        collection = st.selectbox(
            "Search Collection (optional)",
            ["Auto detect", "drug_signals", "reaction_summaries", "patient_reports"]
        )

    if st.button("🔍 Search Evidence", type="primary"):
        if not query:
            st.warning("Please enter a question")
        else:
            with st.spinner("Searching FAERS database..."):
                result = run_rag_with_safety_gate(query)

            # Safety gate status
            show_safety_gate_status(result["passed"], result["score"])

            # Route used
            st.caption(f"Route: {result['route']} | Chunks: {len(result['chunks'])} | Tokens: {result['tokens_used']}")

            # Answer
            st.subheader("Answer")
            st.write(result["safe_answer"])

            # Sources
            if result["chunks"]:
                with st.expander("📚 View Sources"):
                    for i, chunk in enumerate(result["chunks"], 1):
                        st.markdown(f"**Source {i}** ({chunk.get('collection', 'FAERS')}) — Distance: {chunk['distance']:.4f}")
                        st.text(chunk["text"][:300] + "...")
                        st.divider()


# ─────────────────────────────────────────────
# PAGE 3: SUMMARY REPORT
# ─────────────────────────────────────────────

elif page == "📋 Summary Report":
    show_header()
    st.subheader("Clinical Safety Summary Report")
    st.write("Generate complete safety report for a drug")

    drug = st.text_input(
        "Drug Name",
        placeholder="e.g. WARFARIN"
    )

    if st.button("📋 Generate Report", type="primary"):
        if not drug:
            st.warning("Please enter a drug name")
        else:
            with st.spinner(f"Generating safety report for {drug}..."):

                # Get signals
                signal_result = run_signal_detection(drug=drug)

                # Get RAG evidence
                rag_result = run_rag_with_safety_gate(
                    f"Complete safety profile and adverse events for {drug}"
                )

            # Report header
            st.success(f"Safety Report Generated for {drug.upper()}")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Signals", signal_result["total_signals"])
            with col2:
                st.metric("Strong Signals", signal_result["strong_signals"])
            with col3:
                st.metric("Evidence Score", f"{rag_result['score']:.2f}")

            # Signal table
            if not signal_result["dataframe"].empty:
                st.subheader("Safety Signals")
                show_signal_table(signal_result["dataframe"])

            # Evidence
            st.subheader("Evidence Summary")
            show_safety_gate_status(rag_result["passed"], rag_result["score"])
            st.write(rag_result["safe_answer"])

            # Download report
            report_text = f"""CLINICAL SAFETY SUMMARY REPORT
Drug: {drug.upper()}
Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}
Data Source: FDA FAERS 2023 Q4

SIGNAL DETECTION:
Total Signals: {signal_result['total_signals']}
Strong Signals: {signal_result['strong_signals']}

TOP SIGNALS:
{signal_result.get('formatted', 'None')}

EVIDENCE SUMMARY:
Faithfulness Score: {rag_result['score']:.2f}
{rag_result['safe_answer']}

Generated by Clinical AE Intelligence System"""

            st.download_button(
                "⬇️ Download Report",
                data=report_text,
                file_name=f"{drug}_safety_report_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain"
            )


# ─────────────────────────────────────────────
# PAGE 4: REVIEW QUEUE
# ─────────────────────────────────────────────

elif page == "🚩 Review Queue":
    show_header()
    st.subheader("Pharmacovigilance Review Queue")
    st.write("Signals flagged for human expert review")

    queue_file = Path("data/review_queue.json")

    if not queue_file.exists():
        st.info("No signals flagged for review yet")
    else:
        with open(queue_file) as f:
            queue = json.load(f)

        if not queue:
            st.info("Review queue is empty")
        else:
            # Summary metrics
            pending  = len([q for q in queue if q["status"] == "pending"])
            high_pri = len([q for q in queue if q.get("priority") == "high"])

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Items", len(queue))
            with col2:
                st.metric("Pending Review", pending)
            with col3:
                st.metric("High Priority", high_pri)

            st.divider()

            # Show each item
            for item in queue:
                priority_color = {
                    "high":   "🔴",
                    "medium": "🟡",
                    "low":    "🟢"
                }.get(item.get("priority", "medium"), "🟡")

                with st.expander(
                    f"{priority_color} {item['drug']} + {item['reaction']} "
                    f"| PRR: {item.get('prr', 'N/A')} "
                    f"| {item['status'].upper()}"
                ):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Review ID:** {item['id']}")
                        st.write(f"**Drug:** {item['drug']}")
                        st.write(f"**Reaction:** {item['reaction']}")
                        st.write(f"**PRR:** {item.get('prr', 'N/A')}")
                    with col2:
                        st.write(f"**Priority:** {item.get('priority', 'medium').upper()}")
                        st.write(f"**Status:** {item['status'].upper()}")
                        st.write(f"**Reason:** {item['reason']}")
                        st.write(f"**Flagged:** {item['flagged_at'][:10]}")

                    # Update status
                    new_status = st.selectbox(
                        "Update Status",
                        ["pending", "under_review", "resolved", "escalated"],
                        key=f"status_{item['id']}"
                    )

                    if st.button("Update", key=f"btn_{item['id']}"):
                        for q in queue:
                            if q["id"] == item["id"]:
                                q["status"] = new_status
                        with open(queue_file, "w") as f:
                            json.dump(queue, f, indent=2)
                        st.success(f"Status updated to {new_status}")
                        st.rerun()