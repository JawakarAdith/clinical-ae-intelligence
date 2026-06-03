# src/evaluation/ragas_eval.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import os
from groq import Groq
from dotenv import load_dotenv
from loguru import logger
from typing import Dict, List

load_dotenv()

THRESHOLD = 0.7
_groq_client = None


def get_groq():
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _groq_client


def evaluate_faithfulness(
    query: str,
    answer: str,
    chunks: List[Dict]
) -> float:
    """
    Faithfulness check following RAGAS methodology.
    Sends query + answer + context to Groq.
    Groq checks each claim against context.
    Returns score 0 to 1.
    """
    if not chunks:
        return 0.0

    context = "\n".join([chunk["text"] for chunk in chunks])

    prompt = f"""You are evaluating if an AI answer is faithful to its source context.

QUESTION: {query}

SOURCE CONTEXT:
{context}

AI ANSWER:
{answer}

Task:
1. Break the answer into individual claims
2. Check if each claim is supported by the source context
3. Calculate: supported claims / total claims

Return ONLY a number between 0 and 1.
0.0 = nothing supported
1.0 = everything supported
No explanation. Just the number."""

    try:
        response = get_groq().chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=10
        )
        score = float(response.choices[0].message.content.strip())
        return round(max(0.0, min(1.0, score)), 4)

    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        return 0.0


def run_rag_with_safety_gate(query: str) -> Dict:
    from src.rag.graph import run_rag_query
    from src.evaluation.nli_check import run_combined_hallucination_check

    rag_result = run_rag_query(query)
    answer = rag_result["answer"]
    chunks = rag_result["chunks"]
    route  = rag_result["route"]

    if route == "analytics" or not chunks:
        return {
            **rag_result,
            "safe_answer": answer,
            "passed": True,
            "score": 1.0,
            "reason": "Analytics — gate skipped"
        }

    # Combined LLM + NLI check
    check = run_combined_hallucination_check(query, answer, chunks)

    safe_answer = answer if check["passed"] else f"""⚠️ SAFETY GATE BLOCKED
LLM Score: {check['llm_score']:.2f}
NLI Score: {check['nli_score']:.2f}
Combined: {check['combined_score']:.2f}

Answer blocked — may contain hallucinations.
Please rephrase your question.

Unverified answer:
{answer}"""

    return {
        **rag_result,
        "safe_answer": safe_answer,
        "passed": check["passed"],
        "score": check["combined_score"],
        "llm_score": check["llm_score"],
        "nli_score": check["nli_score"],
        "reason": check["reason"]
    }

if __name__ == "__main__":
    result = run_rag_with_safety_gate(
        "What are the side effects of acetaminophen?"
    )
    print(f"Score  : {result['score']}")
    print(f"Passed : {result['passed']}")
    print(f"Reason : {result['reason']}")
    print(f"\nSAFE ANSWER:\n{result['safe_answer']}")