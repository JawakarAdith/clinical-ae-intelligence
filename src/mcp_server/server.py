# src/mcp_server/server.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json
import os
import asyncio
from datetime import datetime
from loguru import logger
from typing import Any

import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

server = Server("clinical-ae-intelligence")
REVIEW_QUEUE_FILE = Path(__file__).resolve().parent.parent.parent / "data/review_queue.json"
PARQUET_PATH = Path(__file__).resolve().parent.parent.parent / "data/processed/faers_merged.parquet"


def load_review_queue() -> list:
    if REVIEW_QUEUE_FILE.exists():
        with open(REVIEW_QUEUE_FILE) as f:
            return json.load(f)
    return []


def save_review_queue(queue: list):
    REVIEW_QUEUE_FILE.parent.mkdir(exist_ok=True)
    with open(REVIEW_QUEUE_FILE, "w") as f:
        json.dump(queue, f, indent=2)


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="detect_signals",
            description="Detect drug safety signals from FDA FAERS data using PRR analysis.",
            inputSchema={
                "type": "object",
                "properties": {
                    "drug": {"type": "string", "description": "Drug name"},
                    "reaction": {"type": "string", "description": "Reaction (optional)"}
                }
            }
        ),
        types.Tool(
            name="get_signal_evidence",
            description="Get RAG evidence for a drug safety question with faithfulness gate.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Safety question"}
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="generate_summary_report",
            description="Generate clinical safety summary report for a drug.",
            inputSchema={
                "type": "object",
                "properties": {
                    "drug": {"type": "string", "description": "Drug name"}
                },
                "required": ["drug"]
            }
        ),
        types.Tool(
            name="flag_for_review",
            description="Flag a drug safety signal for human pharmacovigilance review.",
            inputSchema={
                "type": "object",
                "properties": {
                    "drug": {"type": "string"},
                    "reaction": {"type": "string"},
                    "reason": {"type": "string"},
                    "priority": {"type": "string", "default": "medium"}
                },
                "required": ["drug", "reaction", "reason"]
            }
        )
    ]


@server.call_tool()
async def call_tool(
    name: str,
    arguments: dict[str, Any]
) -> list[types.TextContent]:

    logger.info(f"Tool called: {name} args: {arguments}")

    try:
        if name == "detect_signals":
            import pandas as pd
            from src.signal_detection.prr import (
                calculate_prr,
                detect_signals_for_drug,
                format_signal_for_rag
            )

            drug     = arguments.get("drug", "").upper()
            reaction = arguments.get("reaction")

            # Load only needed columns — much faster than full parquet
            df = pd.read_parquet(
                PARQUET_PATH,
                columns=["drugname", "reaction_pt"]
            )

            if drug and reaction:
                signal = calculate_prr(drug, reaction, df)
                if signal:
                    text = f"""Signal: {drug} + {reaction}
PRR: {signal.prr}
Level: {signal.signal_level}
Cases: {signal.a}
Status: {'⚠️ SIGNAL DETECTED' if signal.is_signal else 'No signal'}"""
                else:
                    text = f"Insufficient data for {drug} + {reaction}"

            elif drug:
                signals = detect_signals_for_drug(
                    drug, df,
                    top_n_reactions=5,  # only top 5 for speed
                    min_prr=2.0
                )
                if signals:
                    text = f"""Signals for {drug}:
Total: {len(signals)}
Strong: {len([s for s in signals if s.signal_level == 'strong'])}

{chr(10).join([format_signal_for_rag(s) for s in signals[:3]])}"""
                else:
                    text = f"No signals found for {drug}"
            else:
                text = "Please provide a drug name"

            return [types.TextContent(type="text", text=text)]

        elif name == "get_signal_evidence":
            from src.evaluation.ragas_eval import run_rag_with_safety_gate
            result = run_rag_with_safety_gate(arguments["query"])
            text = f"""Query: {arguments['query']}
Score: {result['score']:.2f} | Gate: {'PASSED' if result['passed'] else 'BLOCKED'}

{result['safe_answer']}"""
            return [types.TextContent(type="text", text=text)]

        elif name == "generate_summary_report":
            import pandas as pd
            from src.signal_detection.prr import (
                detect_signals_for_drug,
                format_signal_for_rag
            )
            from src.evaluation.ragas_eval import run_rag_with_safety_gate

            drug = arguments["drug"].upper()
            df = pd.read_parquet(
                PARQUET_PATH,
                columns=["drugname", "reaction_pt"]
            )
            signals = detect_signals_for_drug(drug, df, top_n_reactions=5)
            rag = run_rag_with_safety_gate(f"Safety profile for {drug}")

            text = f"""SAFETY REPORT: {drug}
Date: {datetime.now().strftime('%Y-%m-%d')}
Signals: {len(signals)} total, {len([s for s in signals if s.signal_level=='strong'])} strong

TOP SIGNALS:
{chr(10).join([format_signal_for_rag(s) for s in signals[:3]]) if signals else 'None'}

EVIDENCE (score: {rag['score']:.2f}):
{rag['safe_answer'][:500]}"""

            return [types.TextContent(type="text", text=text)]

        elif name == "flag_for_review":
            item = {
                "id": f"REV-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                "drug": arguments["drug"],
                "reaction": arguments["reaction"],
                "reason": arguments["reason"],
                "priority": arguments.get("priority", "medium"),
                "status": "pending",
                "flagged_at": datetime.now().isoformat()
            }
            queue = load_review_queue()
            queue.append(item)
            save_review_queue(queue)
            return [types.TextContent(
                type="text",
                text=f"Flagged: {item['id']} | {item['drug']} + {item['reaction']} | {item['priority'].upper()} priority"
            )]

        else:
            return [types.TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        logger.error(f"Tool error: {e}")
        return [types.TextContent(type="text", text=f"Error: {str(e)}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())