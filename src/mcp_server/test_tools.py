# src/mcp_server/test_tools.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.signal_detection.prr import run_signal_detection
from src.evaluation.ragas_eval import run_rag_with_safety_gate
import json
from datetime import datetime

print("\n=== TEST 1: detect_signals ===")
result = run_signal_detection(drug="ACETAMINOPHEN")
print(f"Total signals: {result['total_signals']}")
print(f"Strong signals: {result['strong_signals']}")
print(result['formatted'])

print("\n=== TEST 2: get_signal_evidence ===")
result = run_rag_with_safety_gate(
    "What are the safety signals for acetaminophen?"
)
print(f"Score  : {result['score']}")
print(f"Passed : {result['passed']}")
print(f"Answer : {result['safe_answer'][:200]}...")

print("\n=== TEST 3: generate_summary_report ===")
signal_result = run_signal_detection(drug="WARFARIN")
rag_result = run_rag_with_safety_gate(
    "Complete safety profile for warfarin"
)
print(f"Signals: {signal_result['total_signals']}")
print(f"Evidence score: {rag_result['score']}")

print("\n=== TEST 4: flag_for_review ===")
review_item = {
    "id": f"REV-{datetime.now().strftime('%Y%m%d%H%M%S')}",
    "drug": "ACETAMINOPHEN",
    "reaction": "Acute hepatic failure",
    "prr": 8.24,
    "reason": "Strong PRR signal detected",
    "priority": "high",
    "status": "pending",
    "flagged_at": datetime.now().isoformat()
}

queue_file = Path("data/review_queue.json")
queue_file.parent.mkdir(exist_ok=True)
queue = []
if queue_file.exists():
    with open(queue_file) as f:
        queue = json.load(f)
queue.append(review_item)
with open(queue_file, "w") as f:
    json.dump(queue, f, indent=2)

print(f"Flagged: {review_item['id']}")
print(f"Queue size: {len(queue)}")