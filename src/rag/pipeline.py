import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import os
from groq import Groq
from dotenv import load_dotenv
from loguru import logger
from typing import List, Dict, Optional

from src.ingestion.embedder import (
    get_chromadb_client,
    get_or_create_collection,
    search_collection,
    EMBEDDING_FUNCTION
)

load_dotenv()

# ─────────────────────────────────────────────
# GROQ CLIENT — singleton
# ─────────────────────────────────────────────

_groq_client = None

def get_groq_client() -> Groq:
    """
    Returns existing Groq client or creates one.
    Loaded once, reused forever.
    """
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")
        _groq_client = Groq(api_key=api_key)
        logger.info("Groq client ready")
    return _groq_client


# ─────────────────────────────────────────────
# CHROMADB CLIENT — singleton
# ─────────────────────────────────────────────

_chroma_client = None

def get_chroma() -> object:
    """
    Returns existing ChromaDB client or creates one.
    Loaded once, reused forever.
    """
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = get_chromadb_client()
        logger.info("ChromaDB client ready")
    return _chroma_client


# ─────────────────────────────────────────────
# RETRIEVER — Find relevant chunks
# ─────────────────────────────────────────────

def determine_collection(query: str) -> str:
    """
    Decide which ChromaDB collection to search
    based on the query content.

    Why: Different questions need different chunk types.
    Searching wrong collection gives bad results.
    """
    query_lower = query.lower()

    # Drug profile questions → drug_signals
    drug_keywords = [
        "safety profile", "how many reports",
        "what reactions does", "side effects of",
        "adverse events for", "reports for"
    ]

    # Reaction questions → reaction_summaries
    reaction_keywords = [
        "which drugs cause", "what causes",
        "drugs associated with", "linked to",
        "reported with", "causes"
    ]

    for keyword in drug_keywords:
        if keyword in query_lower:
            return "drug_signals"

    for keyword in reaction_keywords:
        if keyword in query_lower:
            return "reaction_summaries"

    # Default → patient_reports for specific cases
    return "patient_reports"


def retrieve_context(
    query: str,
    collection_name: Optional[str] = None,
    n_results: int = 5
) -> List[Dict]:
    """
    Search ChromaDB for relevant chunks.

    If collection_name not specified — auto determines
    based on query content.
    """
    client = get_chroma()

    # Auto determine collection if not specified
    if not collection_name:
        collection_name = determine_collection(query)
        logger.info(f"Auto selected collection: {collection_name}")

    results = search_collection(
        client=client,
        collection_name=collection_name,
        query=query,
        n_results=n_results
    )

    logger.info(f"Retrieved {len(results)} chunks from {collection_name}")
    return results


def format_context(chunks: List[Dict]) -> str:
    """
    Format retrieved chunks into a single context string
    for the LLM prompt.

    Why format: LLM needs clean readable context.
    Raw chunk dictionaries would confuse it.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}]\n{chunk['text']}\n"
        )
    return "\n".join(context_parts)


# ─────────────────────────────────────────────
# SYSTEM PROMPT — Defines LLM behavior
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a clinical pharmacovigilance AI assistant.
You analyze FDA FAERS adverse event data to help safety analysts
identify drug safety signals and understand adverse event patterns.

STRICT RULES:
1. Answer ONLY based on the provided context
2. Never make up drug names, reaction counts, or statistics
3. Always cite which source you are using (Source 1, Source 2 etc)
4. If context does not contain enough information say so clearly
5. Be precise with numbers — never round or estimate
6. Flag any patterns that suggest a potential safety signal

Your answers should be:
- Evidence based (cite sources)
- Precise (exact numbers from context)
- Concise (2-3 paragraphs maximum)
- Safety focused (highlight risks clearly)"""


# ─────────────────────────────────────────────
# LLM CALL — Generate answer
# ─────────────────────────────────────────────

def generate_answer(
    query: str,
    context: str,
    model: str = "llama3-8b-8192"
) -> Dict:
    """
    Send query + context to Groq and get answer.

    Why llama3-8b-8192:
    - Free on Groq
    - Fast response
    - Good enough for structured medical text
    - 8192 token context window fits our chunks

    Returns dict with answer and metadata.
    """
    client = get_groq_client()

    user_prompt = f"""Based on the following FDA FAERS adverse event data,
please answer this question:

QUESTION: {query}

CONTEXT FROM FAERS DATABASE:
{context}

Please provide a detailed answer citing the specific sources above."""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,    # low temperature = factual, less creative
            max_tokens=1024,
        )

        answer = response.choices[0].message.content
        tokens_used = response.usage.total_tokens

        return {
            "answer": answer,
            "model": model,
            "tokens_used": tokens_used,
            "status": "success"
        }

    except Exception as e:
        logger.error(f"Groq API error: {e}")
        return {
            "answer": f"Error generating answer: {str(e)}",
            "model": model,
            "tokens_used": 0,
            "status": "error"
        }


# ─────────────────────────────────────────────
# MAIN RAG PIPELINE — Full query flow
# ─────────────────────────────────────────────

def run_rag_query(
    query: str,
    collection_name: str = None,
    n_results: int = 5,
    search_all: bool = False    # ← new parameter
) -> Dict:
    
    logger.info(f"RAG query: {query}")

    if search_all:
        # Search all 3 collections
        all_results = retrieve_from_all_collections(
            query, 
            n_results_each=3
        )
        context = format_combined_context(all_results)
        
        # Flatten for response
        all_chunks = []
        for chunks in all_results.values():
            all_chunks.extend(chunks)
        chunks = all_chunks

    else:
        # Search single best collection
        chunks = retrieve_context(query, collection_name, n_results)
        context = format_context(chunks)

    if not chunks:
        return {
            "query": query,
            "answer": "No relevant information found.",
            "chunks": [],
            "status": "no_results"
        }

    result = generate_answer(query, context)

    return {
        "query": query,
        "answer": result["answer"],
        "chunks": chunks,
        "collection_used": "all" if search_all else (
            collection_name or determine_collection(query)
        ),
        "tokens_used": result["tokens_used"],
        "model": result["model"],
        "status": result["status"]
    }

def retrieve_from_all_collections(
    query: str,
    n_results_each: int = 3
) -> Dict[str, List[Dict]]:
    """
    Search all 3 collections simultaneously.
    Returns results from each.
    Use when query needs complete picture.
    """
    client = get_chroma()
    
    all_results = {}
    
    collections = [
        "drug_signals",
        "reaction_summaries", 
        "patient_reports"
    ]
    
    for collection_name in collections:
        results = search_collection(
            client=client,
            collection_name=collection_name,
            query=query,
            n_results=n_results_each
        )
        all_results[collection_name] = results
        logger.info(f"Retrieved {len(results)} from {collection_name}")
    
    return all_results


def format_combined_context(
    all_results: Dict[str, List[Dict]]
) -> str:
    """
    Format results from all collections
    into one readable context for LLM.
    """
    context_parts = []
    source_num = 1

    # Drug profile first
    if all_results.get("drug_signals"):
        context_parts.append("=== DRUG SAFETY PROFILES ===")
        for chunk in all_results["drug_signals"]:
            context_parts.append(f"[Source {source_num}]\n{chunk['text']}")
            source_num += 1

    # Reaction summaries second
    if all_results.get("reaction_summaries"):
        context_parts.append("\n=== REACTION SUMMARIES ===")
        for chunk in all_results["reaction_summaries"]:
            context_parts.append(f"[Source {source_num}]\n{chunk['text']}")
            source_num += 1

    # Patient reports last
    if all_results.get("patient_reports"):
        context_parts.append("\n=== INDIVIDUAL PATIENT REPORTS ===")
        for chunk in all_results["patient_reports"]:
            context_parts.append(f"[Source {source_num}]\n{chunk['text']}")
            source_num += 1

    return "\n".join(context_parts)

# ─────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    test_queries = [
        "What are the top adverse reactions reported for acetaminophen?",
        "Which drugs are most commonly associated with nausea?",
        "Tell me about adverse events in elderly patients taking warfarin",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"QUERY: {query}")
        print('='*60)

        result = run_rag_query(query)

        print(f"Collection used: {result['collection_used']}")
        print(f"Chunks retrieved: {len(result['chunks'])}")
        print(f"Tokens used: {result['tokens_used']}")
        print(f"\nANSWER:\n{result['answer']}")
        print(f"\nSOURCES:")
        for i, chunk in enumerate(result['chunks'][:2], 1):
            print(f"  Source {i} (distance: {chunk['distance']:.4f}):")
            print(f"  {chunk['text'][:150]}...")