# src/rag/nodes.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import os
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
from loguru import logger
from typing import Dict

from src.rag.state import AgentState
from src.ingestion.embedder import (
    get_chromadb_client,
    search_collection,
    EMBEDDING_FUNCTION
)

load_dotenv()

PROCESSED_DIR = Path("data/processed")

# ─────────────────────────────────────────────
# SINGLETONS
# ─────────────────────────────────────────────

_groq_client = None
_chroma_client = None


def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env")
        _groq_client = Groq(api_key=api_key)
        logger.info("Groq client ready")
    return _groq_client


def get_chroma():
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = get_chromadb_client()
        logger.info("ChromaDB client ready")
    return _chroma_client


# ─────────────────────────────────────────────
# NODE 1: ROUTER NODE
# ─────────────────────────────────────────────

def router_node(state: AgentState) -> AgentState:
    """
    Asks LLM which data sources are needed.
    Updates state with route and collections.
    """
    query = state["query"]
    logger.info(f"Router node: {query}")

    client = get_groq_client()

    routing_prompt = """You are a query router for a pharmacovigilance system.

Given a question decide which data sources are needed.
Return ONLY a comma separated list from these options:

drug_signals        - question about a specific drug safety profile
reaction_summaries  - question about which drugs cause a reaction
patient_reports     - question about individual patient cases
analytics           - question needing counts statistics comparisons
all                 - question needing complete picture

Rules:
- Return minimum sources needed
- Can return multiple separated by comma
- Return ONLY the option names nothing else

Examples:
"What side effects does ibuprofen cause?"
→ drug_signals

"Which drugs cause liver failure?"
→ reaction_summaries

"Tell me about elderly warfarin patients who died"
→ patient_reports,drug_signals

"Which country has most reports and what is aspirin profile?"
→ analytics,drug_signals

"Complete warfarin safety analysis"
→ all"""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": routing_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.0,
            max_tokens=20,
        )

        route_raw = response.choices[0].message.content.strip().lower()
        logger.info(f"LLM router returned: {route_raw}")

        valid_options = {
            "drug_signals",
            "reaction_summaries",
            "patient_reports",
            "analytics",
            "all"
        }

        if "all" in route_raw:
            return {
                **state,
                "route": "all",
                "collections_to_search": [
                    "drug_signals",
                    "reaction_summaries",
                    "patient_reports"
                ],
                "run_analytics": False
            }

        parts = [p.strip() for p in route_raw.split(",")]
        valid_parts = [p for p in parts if p in valid_options]

        if not valid_parts:
            logger.warning("No valid route. Defaulting to patient_reports")
            valid_parts = ["patient_reports"]

        collections = [p for p in valid_parts if p != "analytics"]
        run_analytics = "analytics" in valid_parts
        route = "+".join(valid_parts)

        logger.info(f"Route: {route}")
        logger.info(f"Collections: {collections}")
        logger.info(f"Analytics: {run_analytics}")

        return {
            **state,
            "route": route,
            "collections_to_search": collections,
            "run_analytics": run_analytics
        }

    except Exception as e:
        logger.error(f"Router error: {e}")
        return {
            **state,
            "route": "patient_reports",
            "collections_to_search": ["patient_reports"],
            "run_analytics": False,
            "error": str(e)
        }


# ─────────────────────────────────────────────
# NODE 2: RETRIEVAL NODE
# ─────────────────────────────────────────────

# retrieval_node — return ONLY retrieved_chunks
def retrieval_node(state: AgentState) -> AgentState:
    collections = state["collections_to_search"]
    query = state["query"]

    if not collections:
        logger.info("No collections to search. Skipping retrieval.")
        return {"retrieved_chunks": []}

    logger.info(f"Retrieval node: searching {collections}")
    client = get_chroma()
    all_chunks = []

    for collection_name in collections:
        try:
            results = search_collection(
                client=client,
                collection_name=collection_name,
                query=query,
                n_results=3
            )
            for r in results:
                r["collection"] = collection_name
            all_chunks.extend(results)
            logger.info(f"Retrieved {len(results)} from {collection_name}")
        except Exception as e:
            logger.error(f"Retrieval error for {collection_name}: {e}")

    logger.info(f"Total chunks: {len(all_chunks)}")
    return {"retrieved_chunks": all_chunks}   # ← ONLY this key


# analytics_node — return ONLY analytics_result
def analytics_node(state: AgentState) -> AgentState:
    if not state["run_analytics"]:
        logger.info("Analytics not needed. Skipping.")
        return {"analytics_result": ""}       # ← ONLY this key

    query = state["query"]
    logger.info("Analytics node: running pandas query")

    try:
        df = pd.read_parquet(PROCESSED_DIR / "faers_merged.parquet")
        query_lower = query.lower()
        result_text = ""

        if "country" in query_lower:
            counts = (
                df.groupby("reporter_country")
                .size()
                .sort_values(ascending=False)
                .head(10)
            )
            result_text = "Top 10 Countries by Reports:\n"
            for country, count in counts.items():
                result_text += f"  - {country}: {count:,} reports\n"

        elif "age" in query_lower or "elderly" in query_lower:
            stats = df["age"].describe()
            result_text = f"""Patient Age Statistics:
  Average age : {stats['mean']:.1f} years
  Youngest    : {stats['min']:.0f} years
  Oldest      : {stats['max']:.0f} years
  Median age  : {stats['50%']:.1f} years"""

        elif "gender" in query_lower or "sex" in query_lower:
            counts = df["sex"].value_counts()
            result_text = "Reports by Gender:\n"
            for gender, count in counts.items():
                result_text += f"  - {gender}: {count:,}\n"

        elif "outcome" in query_lower or "death" in query_lower:
            outcome_map = {
                "DE": "Death",
                "LT": "Life Threatening",
                "HO": "Hospitalization",
                "DS": "Disability",
                "OT": "Other Serious",
                "RI": "Required Intervention"
            }
            counts = df["outc_cod"].value_counts().head(10)
            result_text = "Outcome Distribution:\n"
            for outcome, count in counts.items():
                readable = outcome_map.get(
                    str(outcome).split("|")[0].strip(),
                    outcome
                )
                result_text += f"  - {readable}: {count:,}\n"

        else:
            result_text = f"""FAERS Database Overview:
  Total reports    : {len(df):,}
  Unique drugs     : {df['drugname'].nunique():,}
  Unique reactions : {df['reaction_pt'].nunique():,}
  Countries        : {df['reporter_country'].nunique():,}"""

        del df
        logger.info("Analytics complete")
        return {"analytics_result": result_text}  # ← ONLY this key

    except Exception as e:
        logger.error(f"Analytics error: {e}")
        return {"analytics_result": f"Analytics error: {str(e)}"}

# ─────────────────────────────────────────────
# NODE 4: COMBINE NODE
# ─────────────────────────────────────────────

def combine_node(state: AgentState) -> AgentState:
    """
    Merges analytics + chunks into one context string.
    """
    logger.info("Combine node: merging results")

    context_parts = []
    source_num = 1

    if state["analytics_result"]:
        context_parts.append(
            f"[Analytics Data]\n{state['analytics_result']}\n"
        )

    for chunk in state["retrieved_chunks"]:
        collection = chunk.get("collection", "FAERS")
        context_parts.append(
            f"[Source {source_num} — {collection}]\n"
            f"{chunk['text']}\n"
        )
        source_num += 1

    context = "\n".join(context_parts)

    if not context.strip():
        return {
            **state,
            "context": "No relevant data found.",
            "status": "no_results"
        }

    logger.info(f"Context ready: {len(context)} characters")
    return {
        **state,
        "context": context,
        "status": "context_ready"
    }


# ─────────────────────────────────────────────
# NODE 5: ANSWER NODE
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a clinical pharmacovigilance AI assistant.
You analyze FDA FAERS adverse event data to help safety analysts.

STRICT RULES:
1. Answer ONLY based on provided context
2. Never invent drug names numbers or statistics
3. Always cite sources (Source 1, Analytics Data etc)
4. If context is insufficient say so clearly
5. Be precise with exact numbers from context
6. Flag potential safety signals clearly"""


def answer_node(state: AgentState) -> AgentState:
    """
    LLM reads combined context and generates answer.
    Only node that generates text for the user.
    """
    if state["status"] == "no_results":
        return {
            **state,
            "answer": "No relevant information found in FAERS database."
        }

    logger.info("Answer node: generating response")
    client = get_groq_client()

    user_prompt = f"""Answer this question using only the context below.
Cite your sources.

QUESTION: {state['query']}

CONTEXT:
{state['context']}"""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=1024,
        )

        return {
            **state,
            "answer": response.choices[0].message.content,
            "tokens_used": response.usage.total_tokens,
            "model": "llama-3.1-8b-instant",
            "status": "success"
        }

    except Exception as e:
        logger.error(f"Answer node error: {e}")
        return {
            **state,
            "answer": f"Error: {str(e)}",
            "status": "error",
            "error": str(e)
        }