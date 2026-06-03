# src/rag/graph.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from langgraph.graph import StateGraph, END
from loguru import logger

from src.rag.state import AgentState
from src.rag.nodes import (
    router_node,
    retrieval_node,
    analytics_node,
    combine_node,
    answer_node
)


def build_graph() -> StateGraph:

    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("analytics", analytics_node)
    graph.add_node("combine", combine_node)
    graph.add_node("answer", answer_node)

    graph.set_entry_point("router")

    def route_to_nodes(state: dict) -> list:
        next_nodes = []

        if state["collections_to_search"]:
            next_nodes.append("retrieval")

        if state["run_analytics"]:
            next_nodes.append("analytics")

        if not next_nodes:
            next_nodes.append("combine")

        logger.info(f"Next nodes: {next_nodes}")
        return next_nodes

    graph.add_conditional_edges(
        "router",
        route_to_nodes,
        {
            "retrieval": "retrieval",
            "analytics": "analytics",
            "combine": "combine"
        }
    )

    graph.add_edge("retrieval", "combine")
    graph.add_edge("analytics", "combine")
    graph.add_edge("combine", "answer")
    graph.add_edge("answer", END)

    return graph.compile()


_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
        logger.info("LangGraph pipeline ready")
    return _graph


def run_rag_query(query: str) -> dict:
    graph = get_graph()

    initial_state = {
        "query": query,
        "route": "",
        "collections_to_search": [],
        "run_analytics": False,
        "retrieved_chunks": [],
        "analytics_result": "",
        "context": "",
        "answer": "",
        "tokens_used": 0,
        "model": "",
        "status": "pending",
        "error": ""
    }

    logger.info(f"Running graph for: {query}")
    final_state = graph.invoke(initial_state)

    return {
        "query": final_state["query"],
        "answer": final_state["answer"],
        "route": final_state["route"],
        "chunks": final_state["retrieved_chunks"],
        "analytics": final_state["analytics_result"],
        "tokens_used": final_state["tokens_used"],
        "status": final_state["status"]
    }


if __name__ == "__main__":

    test_queries = [
        "Which country has the most adverse event reports?",
        "What are the side effects of acetaminophen?",
        "Which drugs cause nausea?",
        "Tell me about elderly patients who died taking warfarin",
        "Give me a complete safety analysis of ibuprofen",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"QUERY : {query}")
        print(f"{'='*60}")

        result = run_rag_query(query)

        print(f"Route   : {result['route']}")
        print(f"Chunks  : {len(result['chunks'])}")
        print(f"Tokens  : {result['tokens_used']}")
        print(f"\nANSWER:\n{result['answer']}")