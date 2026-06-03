import pandas as pd
from pathlib import Path
from loguru import logger
from typing import List, Dict

PROCESSED_DIR = Path("data/processed")


# ─────────────────────────────────────────────
# CHUNKER 1: Patient Report Chunks
# One chunk per adverse event report
# Best for: "What happened to patients who took Drug X"
# ─────────────────────────────────────────────

def chunk_patient_reports(df: pd.DataFrame) -> List[Dict]:
    """
    Convert each row into a human-readable narrative chunk.
    One chunk = one patient adverse event report.
    
    Why: LLM needs natural language to reason over.
    Raw tabular data confuses it. Narrative is cleaner.
    """
    chunks = []

    for _, row in df.iterrows():
        # Build natural language narrative from structured data
        age = f"{int(row['age'])} year old" if pd.notna(row['age']) else "unknown age"
        sex = {"F": "female", "M": "male"}.get(str(row.get('sex', '')), "unknown sex")
        drug = str(row.get('drugname', 'unknown drug')).strip()
        reaction = str(row.get('reaction_pt', 'unknown reaction')).strip()
        outcome = str(row.get('outc_cod', '')).strip()
        indication = str(row.get('indi_pt', '')).strip()
        country = str(row.get('reporter_country', '')).strip()
        primaryid = str(row.get('primaryid', ''))

        # Map outcome codes to readable text
        outcome_map = {
            "DE": "death",
            "LT": "life threatening",
            "HO": "hospitalization",
            "DS": "disability",
            "CA": "congenital anomaly",
            "OT": "other serious outcome",
            "RI": "required intervention"
        }
        outcome_text = " | ".join([
            outcome_map.get(o.strip(), o.strip())
            for o in outcome.split("|") if o.strip()
        ])

        # Build the narrative text
        text = f"""Adverse Event Report ID: {primaryid}
Patient: {age} {sex} from {country}
Drug: {drug}
Adverse Reaction: {reaction}
Outcome: {outcome_text if outcome_text else 'not specified'}
Indication: {indication if indication else 'not specified'}"""

        chunks.append({
            "text": text,
            "chunk_type": "patient_report",
            "primaryid": primaryid,
            "drug": drug.lower(),
            "reaction": reaction.lower(),
            "outcome": outcome_text,
            "source": "FAERS"
        })

    logger.info(f"Patient report chunks: {len(chunks)}")
    return chunks


# ─────────────────────────────────────────────
# CHUNKER 2: Drug Signal Chunks
# One chunk per drug summarising all its reports
# Best for: "How many reports does Drug X have? What are its top reactions?"
# ─────────────────────────────────────────────

def chunk_drug_signals(df: pd.DataFrame, top_n_drugs: int = 100) -> List[Dict]:
    """
    Aggregate all reports for each drug into one summary chunk.
    One chunk = one drug's complete safety profile summary.
    
    Why: Signal detection queries are drug-centric.
    "Is there a signal for Ibuprofen?" needs a drug-level summary.
    """
    chunks = []

    # Focus on top N drugs by report count (memory friendly)
    top_drugs = df['drugname'].value_counts().head(top_n_drugs).index
    drug_df = df[df['drugname'].isin(top_drugs)]

    for drug_name, group in drug_df.groupby('drugname'):
        total_reports = len(group)
        top_reactions = group['reaction_pt'].value_counts().head(10)
        unique_reactions = group['reaction_pt'].nunique()
        outcomes = group['outc_cod'].value_counts().head(5)
        countries = group['reporter_country'].value_counts().head(5)

        # Format top reactions as readable list
        reactions_text = "\n".join([
            f"  - {reaction}: {count} reports"
            for reaction, count in top_reactions.items()
        ])

        outcomes_text = "\n".join([
            f"  - {outcome}: {count} reports"
            for outcome, count in outcomes.items()
        ])

        text = f"""Drug Safety Profile: {drug_name}
Total Adverse Event Reports: {total_reports}
Unique Reactions Reported: {unique_reactions}

Top 10 Adverse Reactions:
{reactions_text}

Top Outcomes:
{outcomes_text}

Countries Reporting: {', '.join(countries.index.tolist())}"""

        chunks.append({
            "text": text,
            "chunk_type": "drug_signal",
            "drug": str(drug_name).lower(),
            "total_reports": total_reports,
            "unique_reactions": unique_reactions,
            "source": "FAERS"
        })

    logger.info(f"Drug signal chunks: {len(chunks)}")
    return chunks


# ─────────────────────────────────────────────
# CHUNKER 3: Reaction Summary Chunks
# One chunk per reaction summarising all drugs that caused it
# Best for: "Which drugs are associated with liver failure?"
# ─────────────────────────────────────────────

def chunk_reaction_summaries(df: pd.DataFrame, top_n_reactions: int = 200) -> List[Dict]:
    """
    Aggregate all reports for each reaction into one summary chunk.
    One chunk = one reaction's complete drug association summary.
    
    Why: Safety analysts often search reaction-first.
    "Which drugs cause Stevens-Johnson syndrome?" is a reaction query.
    """
    chunks = []

    # Focus on top N reactions by report count
    top_reactions = df['reaction_pt'].value_counts().head(top_n_reactions).index
    reaction_df = df[df['reaction_pt'].isin(top_reactions)]

    for reaction_name, group in reaction_df.groupby('reaction_pt'):
        total_reports = len(group)
        top_drugs = group['drugname'].value_counts().head(10)
        unique_drugs = group['drugname'].nunique()

        drugs_text = "\n".join([
            f"  - {drug}: {count} reports"
            for drug, count in top_drugs.items()
        ])

        text = f"""Reaction Safety Profile: {reaction_name}
Total Reports with this Reaction: {total_reports}
Unique Drugs Associated: {unique_drugs}

Top 10 Drugs Reported with this Reaction:
{drugs_text}"""

        chunks.append({
            "text": text,
            "chunk_type": "reaction_summary",
            "reaction": str(reaction_name).lower(),
            "total_reports": total_reports,
            "unique_drugs": unique_drugs,
            "source": "FAERS"
        })

    logger.info(f"Reaction summary chunks: {len(chunks)}")
    return chunks


# ─────────────────────────────────────────────
# MAIN: Run all chunkers
# ─────────────────────────────────────────────

def run_chunking(sample_size: int = 50000) -> Dict[str, List[Dict]]:
    """
    Load parquet and run all 3 chunkers.
    
    sample_size: number of rows for patient report chunks
    (2.8M patient chunks would be too large for 8GB RAM)
    Drug and reaction chunks aggregate data so no sampling needed.
    """
    logger.info("Loading parquet file...")
    df = pd.read_parquet(PROCESSED_DIR / "faers_merged.parquet")
    logger.info(f"Loaded {len(df)} rows")

    # For patient report chunks — sample to keep memory manageable
    # on 8GB RAM system
    df_sample = df.sample(n=min(sample_size, len(df)), random_state=42)
    logger.info(f"Sampled {len(df_sample)} rows for patient report chunks")

    # Run all 3 chunkers
    patient_chunks = chunk_patient_reports(df_sample)
    drug_chunks = chunk_drug_signals(df, top_n_drugs=100)
    reaction_chunks = chunk_reaction_summaries(df, top_n_reactions=200)

    all_chunks = {
        "patient_reports": patient_chunks,
        "drug_signals": drug_chunks,
        "reaction_summaries": reaction_chunks
    }

    # Print summary
    total = sum(len(v) for v in all_chunks.values())
    logger.success(f"Total chunks created: {total}")
    logger.success(f"  Patient report chunks : {len(patient_chunks)}")
    logger.success(f"  Drug signal chunks    : {len(drug_chunks)}")
    logger.success(f"  Reaction summary chunks: {len(reaction_chunks)}")

    return all_chunks


if __name__ == "__main__":
    chunks = run_chunking()

    # Preview one chunk from each type
    print("\n--- PATIENT REPORT CHUNK SAMPLE ---")
    print(chunks["patient_reports"][0]["text"])

    print("\n--- DRUG SIGNAL CHUNK SAMPLE ---")
    print(chunks["drug_signals"][0]["text"])

    print("\n--- REACTION SUMMARY CHUNK SAMPLE ---")
    print(chunks["reaction_summaries"][0]["text"])