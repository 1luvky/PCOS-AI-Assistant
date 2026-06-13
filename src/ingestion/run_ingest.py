"""
src/ingestion/run_ingest.py
CLI: python -m src.ingestion.run_ingest [--force]
"""
from __future__ import annotations

import argparse
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PCOS knowledge base into ChromaDB.")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if chunks exist.")
    args = parser.parse_args()

    from src.ingestion.vector_store import get_vector_store, chunk_count
    from src.ingestion.loader import load_all_documents
    from src.ingestion.chunker import chunk_documents

    count = chunk_count()
    if count > 0 and not args.force:
        print(f"\n  Already ingested ({count} chunks). Use --force to re-ingest.\n")
        return

    print("Loading documents…")
    docs = load_all_documents()
    print(f"  {len(docs)} document(s) loaded.")

    print("Chunking…")
    chunks = chunk_documents(docs)
    print(f"  {len(chunks)} chunks produced.")

    # print("Embedding and storing…")
    print("Embedding and storing…")
    store = get_vector_store()

    import time

    BATCH_SIZE = 50   # smaller batch (IMPORTANT)
    BASE_DELAY = 5    # base delay

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1

        print(f"  Processing batch {batch_num} ({len(batch)} chunks)...")

        retries = 0
        max_retries = 5

        while retries < max_retries:
            try:
                store.add_documents(batch)
                break  # success → exit retry loop

            except Exception as e:
                retries += 1
                wait_time = BASE_DELAY * (2 ** retries)

                print(f"  Rate limit hit. Retry {retries} in {wait_time}s...")
                time.sleep(wait_time)

    # small delay even after success
    time.sleep(2)
    by_tier: dict = defaultdict(int)
    for c in chunks:
        by_tier[c.metadata.get("tier", "unknown")] += 1

    print(f"\n── Ingestion Complete ─────────────────────────")
    print(f"  Total chunks: {len(chunks)}")
    for tier, n in by_tier.items():
        print(f"    {tier:<22} {n}")
    print("───────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()
