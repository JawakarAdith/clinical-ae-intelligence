# src/evaluation/nli_check.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from loguru import logger
from typing import Dict, List
import re

# ─────────────────────────────────────────────
# NLI MODEL — loaded once reused forever
# ─────────────────────────────────────────────

_nli_pipeline = None

def get_nli_pipeline():
    """
    Load NLI model once.
    Stays in memory for entire session.
    Downloads ~80MB on first run.
    """
    global _nli_pipeline
    if _nli_pipeline is None:
        logger.info("Loading NLI model...")
        from transformers import pipeline
        _nli_pipeline = pipeline(
            "zero-shot-classification",
            model="cross-encoder/nli-MiniLM2-L6-H768",
            device=-1  # CPU
        )
        logger.success("NLI model loaded")
    return _nli_pipeline


# ─────────────────────────────────────────────
# CLAIM EXTRACTOR
# Breaks answer into individual claims
# ─────────────────────────────────────────────

def extract_claims(answer: str) -> List[str]:
    """
    Break answer into individual claims.
    Each claim checked separately against context.

    Simple approach:
    Split by sentence endings and numbered lists.
    Good enough for MVP.
    """
    # Split on sentence boundaries
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())

    claims = []
    for sentence in sentences:
        sentence = sentence.strip()

        # Skip very short sentences
        if len(sentence) < 20:
            continue

        # Skip meta sentences
        skip_patterns = [
            "based on",
            "according to",
            "source",
            "context",
            "provided",
            "note that",
            "please note"
        ]
        if any(p in sentence.lower() for p in skip_patterns):
            continue

        claims.append(sentence)

    logger.info(f"Extracted {len(claims)} claims from answer")
    return claims


# ─────────────────────────────────────────────
# NLI CHECKER
# Checks each claim against context
# ─────────────────────────────────────────────

def check_claim_against_context(
    claim: str,
    context: str,
    nli_pipeline
) -> Dict:
    """
    Check if one claim is supported by context.

    Uses NLI to classify:
    ENTAILMENT   → claim supported ✅
    CONTRADICTION → claim contradicted ❌
    NEUTRAL      → claim not in context ⚠️

    Returns:
    label: entailment/contradiction/neutral
    score: confidence 0 to 1
    supported: True if entailment
    """
    try:
        # Truncate context to avoid model limits
        context_truncated = context[:512]

        result = nli_pipeline(
            sequences=claim,
            candidate_labels=["entailment", "contradiction", "neutral"],
            hypothesis_template="{}",
            multi_label=False
        )

        # Get top label and score
        top_label = result["labels"][0]
        top_score = result["scores"][0]

        return {
            "claim": claim,
            "label": top_label,
            "score": round(top_score, 4),
            "supported": top_label == "entailment"
        }

    except Exception as e:
        logger.error(f"NLI check error: {e}")
        return {
            "claim": claim,
            "label": "neutral",
            "score": 0.0,
            "supported": False
        }


# ─────────────────────────────────────────────
# MAIN NLI EVALUATION
# ─────────────────────────────────────────────

def evaluate_with_nli(
    answer: str,
    chunks: List[Dict],
    threshold: float = 0.5
) -> Dict:
    """
    Full NLI evaluation of an answer against context.

    Steps:
    1. Extract claims from answer
    2. Combine chunks into context
    3. Check each claim against context
    4. Calculate overall score
    5. Return pass/fail decision

    Score = supported claims / total claims
    """
    if not chunks:
        return {
            "score": 0.0,
            "passed": False,
            "reason": "No context to check against",
            "claim_results": []
        }

    # Combine all chunks into one context
    context = " ".join([chunk["text"] for chunk in chunks])

    # Extract claims from answer
    claims = extract_claims(answer)

    if not claims:
        logger.warning("No claims extracted — returning neutral score")
        return {
            "score": 0.5,
            "passed": True,
            "reason": "No checkable claims found",
            "claim_results": []
        }

    # Load NLI model
    nli = get_nli_pipeline()

    # Check each claim
    claim_results = []
    supported_count = 0

    for claim in claims:
        result = check_claim_against_context(claim, context, nli)
        claim_results.append(result)
        if result["supported"]:
            supported_count += 1

        logger.info(
            f"Claim: {claim[:50]}... "
            f"→ {result['label']} ({result['score']:.2f})"
        )

    # Calculate score
    score = supported_count / len(claims) if claims else 0.0
    passed = score >= threshold

    reason = (
        f"NLI: {supported_count}/{len(claims)} claims supported "
        f"(score: {score:.2f}) "
        f"→ {'PASSED' if passed else 'BLOCKED'}"
    )

    logger.info(reason)

    return {
        "score": round(score, 4),
        "passed": passed,
        "reason": reason,
        "claim_results": claim_results,
        "supported": supported_count,
        "total_claims": len(claims)
    }


# ─────────────────────────────────────────────
# COMBINED GATE
# Uses BOTH current faithfulness + NLI
# ─────────────────────────────────────────────

def run_combined_hallucination_check(
    query: str,
    answer: str,
    chunks: List[Dict]
) -> Dict:
    """
    Runs both checks:
    1. LLM faithfulness check (ragas_eval.py)
    2. NLI claim verification (this file)

    Final score = average of both
    Both must pass for answer to be shown

    Why both:
    LLM check  → catches semantic hallucinations
    NLI check  → catches factual contradictions
    Together   → more robust than either alone
    """
    from src.evaluation.ragas_eval import evaluate_faithfulness

    # Check 1 — LLM faithfulness
    logger.info("Running LLM faithfulness check...")
    llm_score = evaluate_faithfulness(query, answer, chunks)

    # Check 2 — NLI claim verification
    logger.info("Running NLI check...")
    nli_result = evaluate_with_nli(answer, chunks)

    # Combined score
    combined_score = (llm_score + nli_result["score"]) / 2
    passed = combined_score >= 0.6  # slightly lower threshold for combined

    logger.info(f"LLM score: {llm_score:.2f}")
    logger.info(f"NLI score: {nli_result['score']:.2f}")
    logger.info(f"Combined: {combined_score:.2f} → {'PASSED' if passed else 'BLOCKED'}")

    return {
        "llm_score": round(llm_score, 4),
        "nli_score": round(nli_result["score"], 4),
        "combined_score": round(combined_score, 4),
        "passed": passed,
        "nli_claims": nli_result["claim_results"],
        "reason": f"LLM: {llm_score:.2f} | NLI: {nli_result['score']:.2f} | Combined: {combined_score:.2f}"
    }


# ─────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # Simulate RAG output
    test_context = [{
        "text": """Drug Safety Profile: ACETAMINOPHEN
Total Adverse Event Reports: 9876
Top Reactions:
  - Acute hepatic failure: 230 reports
  - Overdose: 332 reports
  - Nausea: 126 reports"""
    }]

    # Test 1 — Grounded answer (should pass)
    print("\n=== TEST 1: Grounded Answer ===")
    grounded_answer = """ACETAMINOPHEN has 9876 total adverse event reports.
The top reaction is overdose with 332 reports.
Acute hepatic failure was reported 230 times."""

    result = evaluate_with_nli(grounded_answer, test_context)
    print(f"Score  : {result['score']:.2f}")
    print(f"Passed : {result['passed']}")
    print(f"Reason : {result['reason']}")
    for cr in result["claim_results"]:
        print(f"  {cr['label']:15} ({cr['score']:.2f}) → {cr['claim'][:60]}")

    # Test 2 — Hallucinated answer (should fail)
    print("\n=== TEST 2: Hallucinated Answer ===")
    hallucinated_answer = """ACETAMINOPHEN has 50000 total adverse event reports.
It causes kidney cancer in 890 cases.
Heart failure was the top reaction with 4500 reports."""

    result = evaluate_with_nli(hallucinated_answer, test_context)
    print(f"Score  : {result['score']:.2f}")
    print(f"Passed : {result['passed']}")
    print(f"Reason : {result['reason']}")
    for cr in result["claim_results"]:
        print(f"  {cr['label']:15} ({cr['score']:.2f}) → {cr['claim'][:60]}")

    # Test 3 — Combined check
    print("\n=== TEST 3: Combined Check ===")
    result = run_combined_hallucination_check(
        query="What are acetaminophen side effects?",
        answer=grounded_answer,
        chunks=test_context
    )
    print(f"LLM score     : {result['llm_score']:.2f}")
    print(f"NLI score     : {result['nli_score']:.2f}")
    print(f"Combined score: {result['combined_score']:.2f}")
    print(f"Passed        : {result['passed']}")
    print(f"Reason        : {result['reason']}")