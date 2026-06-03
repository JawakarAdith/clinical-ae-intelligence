import gc
import chromadb
import pandas as pd
from chromadb.utils import embedding_functions
from pathlib import Path
from loguru import logger
from typing import List, Dict

from src.ingestion.chunker import (
    chunk_drug_signals,
    chunk_reaction_summaries,
    chunk_patient_reports
)

CHROMADB_DIR = Path("data/chromadb")
CHROMADB_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR = Path("data/processed")

EMBEDDING_FUNCTION = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)


def get_chromadb_client() -> chromadb.PersistentClient:
    client = chromadb.PersistentClient(path=str(CHROMADB_DIR))
    logger.info(f"ChromaDB client ready at: {CHROMADB_DIR}")
    return client


def get_or_create_collection(
    client: chromadb.PersistentClient,
    name: str
) -> chromadb.Collection:
    collection = client.get_or_create_collection(
        name=name,
        embedding_function=EMBEDDING_FUNCTION,
        metadata={"hnsw:space": "cosine"}
    )
    logger.info(f"Collection '{name}': {collection.count()} existing chunks")
    return collection


def embed_and_store(
    chunks: List[Dict],
    collection: chromadb.Collection,
    chunk_type: str,
    batch_size: int = 100
) -> int:
    existing_count = collection.count()
    if existing_count >= len(chunks):
        logger.info(f"'{chunk_type}' already embedded. Skipping.")
        return existing_count

    start_index = existing_count
    chunks_to_embed = chunks[start_index:]
    stored = 0
    total_batches = (len(chunks_to_embed) + batch_size - 1) // batch_size

    for batch_num in range(total_batches):
        batch_start = batch_num * batch_size
        batch_end = min(batch_start + batch_size, len(chunks_to_embed))
        batch = chunks_to_embed[batch_start:batch_end]

        ids = []
        documents = []
        metadatas = []

        for i, chunk in enumerate(batch):
            global_index = start_index + batch_start + i
            metadata = {
                "chunk_type": str(chunk.get("chunk_type", chunk_type)),
                "source": str(chunk.get("source", "FAERS")),
            }

            if chunk_type == "patient_reports":
                metadata["drug"] = str(chunk.get("drug", ""))
                metadata["reaction"] = str(chunk.get("reaction", ""))
                metadata["primaryid"] = str(chunk.get("primaryid", ""))

            elif chunk_type == "drug_signals":
                metadata["drug"] = str(chunk.get("drug", ""))
                metadata["total_reports"] = int(chunk.get("total_reports", 0))

            elif chunk_type == "reaction_summaries":
                metadata["reaction"] = str(chunk.get("reaction", ""))
                metadata["total_reports"] = int(chunk.get("total_reports", 0))

            ids.append(f"{chunk_type}_{global_index}")
            documents.append(chunk["text"])
            metadatas.append(metadata)

        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )
        stored += len(ids)

        if (batch_num + 1) % 10 == 0 or batch_num == total_batches - 1:
            logger.info(
                f"  [{chunk_type}] Batch {batch_num + 1}/{total_batches} "
                f"— {stored + existing_count} stored"
            )

    logger.success(f"'{chunk_type}': {stored} new chunks stored")
    return stored


def search_collection(
    client: chromadb.PersistentClient,
    collection_name: str,
    query: str,
    n_results: int = 5,
    filters: Dict = None
) -> List[Dict]:
    collection = client.get_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION
    )
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=filters
    )
    formatted = []
    for i, doc in enumerate(results["documents"][0]):
        formatted.append({
            "text": doc,
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })
    return formatted


def run_embedding_pipeline():
    """
    Memory safe pipeline.
    Loads data in small batches.
    Deletes from RAM after storing to ChromaDB.
    """
    logger.info("Loading parquet file...")
    df = pd.read_parquet(PROCESSED_DIR / "faers_merged.parquet")
    logger.info(f"Loaded {len(df)} rows")

    client = get_chromadb_client()

    # ── 1. Drug signals ─────────────────────────
    logger.info("Processing drug signal chunks...")
    drug_chunks = chunk_drug_signals(df, top_n_drugs=100)
    collection = get_or_create_collection(client, "drug_signals")
    embed_and_store(drug_chunks, collection, "drug_signals")
    del drug_chunks
    gc.collect()
    logger.info("Drug chunks freed from RAM")

    # ── 2. Reaction summaries ────────────────────
    logger.info("Processing reaction summary chunks...")
    reaction_chunks = chunk_reaction_summaries(df, top_n_reactions=200)
    collection = get_or_create_collection(client, "reaction_summaries")
    embed_and_store(reaction_chunks, collection, "reaction_summaries")
    del reaction_chunks
    gc.collect()
    logger.info("Reaction chunks freed from RAM")

    # ── 3. Patient reports (mini batch) ─────────
    logger.info("Processing patient report chunks in mini batches...")
    collection = get_or_create_collection(client, "patient_reports")

    df_sample = df.sample(n=min(10000, len(df)), random_state=42)
    del df          # free 800MB RAM before patient processing
    gc.collect()
    logger.info("Original dataframe freed from RAM")

    MINI_BATCH = 1000
    total = len(df_sample)
    global_chunk_index = 0

    for start in range(0, total, MINI_BATCH):
        end = min(start + MINI_BATCH, total)
        batch_df = df_sample.iloc[start:end]

        batch_chunks = chunk_patient_reports(batch_df)

        # Manually assign correct IDs continuing from last batch
        ids = []
        documents = []
        metadatas = []

        for i, chunk in enumerate(batch_chunks):
            ids.append(f"patient_reports_{global_chunk_index}")
            documents.append(chunk["text"])
            metadatas.append({
                "chunk_type": "patient_report",
                "source": "FAERS",
                "drug": str(chunk.get("drug", "")),
                "reaction": str(chunk.get("reaction", "")),
                "primaryid": str(chunk.get("primaryid", ""))
            })
            global_chunk_index += 1

        collection.add(ids=ids, documents=documents, metadatas=metadatas)

        del batch_chunks, batch_df, ids, documents, metadatas
        gc.collect()

        logger.info(f"Patient reports: {end}/{total} rows processed")

    logger.success("Embedding pipeline complete!")
    logger.success(f"ChromaDB saved at: {CHROMADB_DIR}")

    # ── Test search ──────────────────────────────
    logger.info("\nTesting search...")
    test_queries = [
        ("drug_signals", "liver failure acetaminophen"),
        ("reaction_summaries", "which drugs cause nausea"),
        ("patient_reports", "elderly patient death warfarin"),
    ]

    for collection_name, query in test_queries:
        print(f"\n--- Query: '{query}' ---")
        results = search_collection(client, collection_name, query, n_results=2)
        for r in results:
            print(f"Distance: {r['distance']:.4f}")
            print(r["text"][:300])
            print()


if __name__ == "__main__":
    run_embedding_pipeline()