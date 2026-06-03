# src/signal_detection/prr.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import numpy as np
from loguru import logger
from typing import Dict, List, Optional
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# ─────────────────────────────────────────────
# SIGNAL RESULT — clean data structure
# ─────────────────────────────────────────────

@dataclass
class SignalResult:
    """
    Result of PRR calculation for one drug-reaction pair.
    
    drug         → drug name
    reaction     → reaction name
    prr          → proportional reporting ratio
    a            → drug+reaction reports
    b            → all drug reports
    c            → other drugs+reaction reports
    d            → all other drug reports
    signal_level → none/weak/moderate/strong
    """
    drug: str
    reaction: str
    prr: float
    a: int          # drug + reaction count
    b: int          # total drug reports
    c: int          # other drugs + reaction count
    d: int          # total other drug reports
    signal_level: str
    is_signal: bool


# ─────────────────────────────────────────────
# PRR CALCULATOR
# ─────────────────────────────────────────────

def calculate_prr(
    drug: str,
    reaction: str,
    df: pd.DataFrame
) -> Optional[SignalResult]:
    """
    Calculate PRR for one drug-reaction pair.
    
    Steps:
    1. Count drug + reaction reports (a)
    2. Count all drug reports (b)
    3. Count other drugs + reaction reports (c)
    4. Count all other drug reports (d)
    5. Apply PRR formula
    6. Determine signal level
    """
    drug_lower = drug.lower().strip()
    reaction_lower = reaction.lower().strip()

    # Normalize dataframe columns
    df_copy = df.copy()
    df_copy["drugname_lower"] = df_copy["drugname"].str.lower().str.strip()
    df_copy["reaction_lower"] = df_copy["reaction_pt"].str.lower().str.strip()

    # a: reports of this drug WITH this reaction
    a = len(df_copy[
        (df_copy["drugname_lower"] == drug_lower) &
        (df_copy["reaction_lower"] == reaction_lower)
    ])

    # Need at least 3 cases to calculate signal
    # Standard pharmacovigilance threshold
    if a < 3:
        logger.debug(f"Too few cases ({a}) for {drug} + {reaction}")
        return None

    # b: ALL reports of this drug
    b = len(df_copy[df_copy["drugname_lower"] == drug_lower])

    if b == 0:
        logger.debug(f"Drug not found: {drug}")
        return None

    # c: reports of OTHER drugs WITH this reaction
    c = len(df_copy[
        (df_copy["drugname_lower"] != drug_lower) &
        (df_copy["reaction_lower"] == reaction_lower)
    ])

    # d: ALL reports of OTHER drugs
    d = len(df_copy[df_copy["drugname_lower"] != drug_lower])

    if c == 0 or d == 0:
        logger.debug(f"Insufficient data for comparison")
        return None

    # PRR formula
    prr = (a / b) / (c / d)

    # Signal level classification
    # Standard EMA/FDA thresholds
    if prr >= 4 and a >= 3:
        signal_level = "strong"
        is_signal = True
    elif prr >= 2 and a >= 3:
        signal_level = "moderate"
        is_signal = True
    elif prr >= 1.5 and a >= 3:
        signal_level = "weak"
        is_signal = False
    else:
        signal_level = "none"
        is_signal = False

    logger.info(
        f"PRR({drug}, {reaction}) = {prr:.2f} "
        f"[a={a}, b={b}, c={c}, d={d}] "
        f"→ {signal_level}"
    )

    return SignalResult(
        drug=drug,
        reaction=reaction,
        prr=round(prr, 4),
        a=a,
        b=b,
        c=c,
        d=d,
        signal_level=signal_level,
        is_signal=is_signal
    )


# ─────────────────────────────────────────────
# BATCH SIGNAL DETECTION
# Scan top drugs for all their signals
# ─────────────────────────────────────────────

def detect_signals_for_drug(
    drug: str,
    df: pd.DataFrame,
    top_n_reactions: int = 5,
    min_prr: float = 2.0
) -> List[SignalResult]:
    """
    Find all signals for one drug.
    Checks top N reactions reported with this drug.
    Returns only signals above min_prr threshold.
    """
    drug_lower = drug.lower().strip()

    # Get top reactions for this drug
    drug_reactions = df[
        df["drugname"].str.lower().str.strip() == drug_lower
    ]["reaction_pt"].value_counts().head(top_n_reactions)

    if drug_reactions.empty:
        logger.warning(f"No reactions found for drug: {drug}")
        return []

    signals = []
    for reaction, count in drug_reactions.items():
        result = calculate_prr(drug, str(reaction), df)
        if result and result.prr >= min_prr:
            signals.append(result)

    # Sort by PRR descending
    signals.sort(key=lambda x: x.prr, reverse=True)
    logger.info(f"Found {len(signals)} signals for {drug}")
    return signals


def detect_top_signals(
    df: pd.DataFrame,
    top_n_drugs: int = 20,
    top_n_reactions: int = 10,
    min_prr: float = 2.0
) -> List[SignalResult]:
    """
    Scan top drugs and find all signals.
    Returns ranked list of all signals found.

    This is what signal detection systems do:
    automated scanning across all drug-reaction pairs.
    """
    logger.info(f"Scanning top {top_n_drugs} drugs for signals...")

    # Get top drugs by report count
    top_drugs = df["drugname"].value_counts().head(top_n_drugs).index.tolist()

    all_signals = []
    for drug in top_drugs:
        drug_signals = detect_signals_for_drug(
            drug, df,
            top_n_reactions=top_n_reactions,
            min_prr=min_prr
        )
        all_signals.extend(drug_signals)

    # Sort all signals by PRR
    all_signals.sort(key=lambda x: x.prr, reverse=True)
    logger.success(f"Total signals detected: {len(all_signals)}")
    return all_signals


# ─────────────────────────────────────────────
# SIGNAL SUMMARY — format for LLM context
# ─────────────────────────────────────────────

def format_signal_for_rag(signal: SignalResult) -> str:
    """
    Format signal result as text for RAG pipeline.
    LLM reads this to generate safety reports.
    """
    return f"""Signal Detection Result:
Drug: {signal.drug}
Reaction: {signal.reaction}
PRR: {signal.prr} ({signal.signal_level} signal)
Evidence:
  - {signal.a} reports of {signal.drug} with {signal.reaction}
  - {signal.b} total {signal.drug} reports
  - PRR of {signal.prr} means this reaction is {signal.prr:.1f}x more likely
    to be reported with {signal.drug} than with other drugs
Signal Status: {'⚠️ SIGNAL DETECTED' if signal.is_signal else 'No signal'}"""


def signals_to_dataframe(signals: List[SignalResult]) -> pd.DataFrame:
    """Convert signal results to DataFrame for display."""
    if not signals:
        return pd.DataFrame()

    return pd.DataFrame([{
        "Drug": s.drug,
        "Reaction": s.reaction,
        "PRR": s.prr,
        "Cases (a)": s.a,
        "Total Drug Reports (b)": s.b,
        "Signal Level": s.signal_level,
        "Is Signal": s.is_signal
    } for s in signals])


# ─────────────────────────────────────────────
# MAIN ENTRY POINT
# Called by MCP tools and Streamlit
# ─────────────────────────────────────────────

def run_signal_detection(
    drug: str = None,
    reaction: str = None,
    top_n_drugs: int = 20,
    df: pd.DataFrame = None
) -> Dict:
    """
    Main function for signal detection.
    Called by:
    - MCP detect_signals() tool
    - Streamlit UI
    - LangGraph signal node

    Three modes:
    1. drug + reaction → single PRR calculation
    2. drug only       → all signals for that drug
    3. neither         → top signals across all drugs
    """
    logger.info(f"Signal detection: drug={drug} reaction={reaction}")

    # Load data
    df = pd.read_parquet(PROCESSED_DIR / "faers_merged.parquet")

    # Mode 1: specific drug-reaction pair
    if drug and reaction:
        result = calculate_prr(drug, reaction, df)
        if not result:
            return {
                "mode": "single",
                "drug": drug,
                "reaction": reaction,
                "signal": None,
                "message": f"Insufficient data for {drug} + {reaction}",
                "formatted": f"No signal data available for {drug} + {reaction}"
            }
        return {
            "mode": "single",
            "drug": drug,
            "reaction": reaction,
            "signal": result,
            "is_signal": result.is_signal,
            "prr": result.prr,
            "signal_level": result.signal_level,
            "formatted": format_signal_for_rag(result)
        }

    # Mode 2: all signals for one drug
    elif drug:
        signals = detect_signals_for_drug(drug, df)
        df_signals = signals_to_dataframe(signals)
        return {
            "mode": "drug",
            "drug": drug,
            "signals": signals,
            "total_signals": len(signals),
            "strong_signals": len([s for s in signals if s.signal_level == "strong"]),
            "dataframe": df_signals,
            "formatted": "\n\n".join([format_signal_for_rag(s) for s in signals[:5]])
        }

    # Mode 3: top signals across all drugs
    else:
        signals = detect_top_signals(df, top_n_drugs=top_n_drugs)
        df_signals = signals_to_dataframe(signals)
        return {
            "mode": "top",
            "signals": signals,
            "total_signals": len(signals),
            "strong_signals": len([s for s in signals if s.signal_level == "strong"]),
            "dataframe": df_signals,
            "formatted": "\n\n".join([format_signal_for_rag(s) for s in signals[:5]])
        }


# ─────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # Test 1: Single drug-reaction PRR
    print("\n=== TEST 1: Single PRR ===")
    result = run_signal_detection(
        drug="ACETAMINOPHEN",
        reaction="Acute hepatic failure"
    )
    print(result["formatted"])

    # Test 2: All signals for one drug
    print("\n=== TEST 2: Drug Signals ===")
    result = run_signal_detection(drug="ACETAMINOPHEN")
    print(f"Total signals: {result['total_signals']}")
    print(f"Strong signals: {result['strong_signals']}")
    if result["signals"]:
        print(result["formatted"])

    # Test 3: Top signals across all drugs
    print("\n=== TEST 3: Top Signals ===")
    result = run_signal_detection(top_n_drugs=5)
    print(f"Total signals found: {result['total_signals']}")
    print(f"Strong signals: {result['strong_signals']}")
    if not result["dataframe"].empty:
        print(result["dataframe"].head(10).to_string(index=False))