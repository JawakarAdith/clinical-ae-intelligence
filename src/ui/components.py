# src/ui/components.py

import streamlit as st


def show_header():
    """App header shown on every page."""
    st.title("🔬 Clinical AE Intelligence System")
    st.caption("FDA FAERS Adverse Event Analysis | Powered by LangGraph + RAG")
    st.divider()


def show_signal_badge(signal_level: str, prr: float):
    """Color coded signal badge."""
    colors = {
        "strong":   "🔴",
        "moderate": "🟡",
        "weak":     "🟢",
        "none":     "⚪"
    }
    icon = colors.get(signal_level, "⚪")
    st.metric(
        label="Signal Level",
        value=f"{icon} {signal_level.upper()}",
        delta=f"PRR: {prr}"
    )


def show_safety_gate_status(passed: bool, score: float):
    """Show safety gate result."""
    if passed:
        st.success(f"✅ Safety Gate PASSED — Faithfulness: {score:.2f}")
    else:
        st.error(f"⚠️ Safety Gate BLOCKED — Faithfulness: {score:.2f}")


def show_signal_table(signals_df):
    """Display signals as colored table."""
    if signals_df.empty:
        st.info("No signals found")
        return

    st.dataframe(
        signals_df,
        use_container_width=True,
        column_config={
            "PRR": st.column_config.NumberColumn(
                "PRR Score",
                format="%.2f"
            ),
            "Is Signal": st.column_config.CheckboxColumn(
                "Signal?"
            )
        }
    )