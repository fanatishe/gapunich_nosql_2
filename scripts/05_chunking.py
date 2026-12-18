"""Compare fixed-size and sentence-aware chunking on the 30 longest abstracts."""
from __future__ import annotations

import os
import re
from typing import Iterable

import pandas as pd
from tqdm import tqdm

from common import Specter2Encoder, batched, ensure_pinecone_index, get_pinecone_client

FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"
MAX_PAPERS = 30
CHUNK_WORDS = 120
FIXED_OVERLAP = 20
SEMANTIC_OVERLAP_SENTENCES = 1
UPSERT_BATCH_SIZE = 200
SEARCH_TOP_K = 5


def fixed_size_chunks(text: str, chunk_words: int = CHUNK_WORDS,
                      overlap: int = FIXED_OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")
    step = chunk_words - overlap
    chunks: list[str] = []
    start = 0
    while start < len(words):
        chunk = " ".join(words[start : start + chunk_words])
        if chunk:
            chunks.append(chunk)
        # Do not create an extra chunk that contains only the previous overlap.
        if start + chunk_words >= len(words):
            break
        start += step
    return chunks


def semantic_chunks(text: str, chunk_words: int = CHUNK_WORDS,
                    overlap_sentences: int = SEMANTIC_OVERLAP_SENTENCES) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = sentence.split()
        # Avoid creating an enormous chunk when a single sentence is unusually long.
        if len(sentence_words) > chunk_words:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_words = 0
            chunks.extend(fixed_size_chunks(sentence, chunk_words, overlap=0))
            continue

        if current and current_words + len(sentence_words) > chunk_words:
            chunks.append(" ".join(current))
            keep = current[-overlap_sentences:] if overlap_sentences else []
            current = list(keep)
            current_words = sum(len(item.split()) for item in current)

        current.append(sentence)
        current_words += len(sentence_words)

    if current:
        chunks.append(" ".join(current))
    return [chunk for chunk in chunks if chunk]


def make_chunk_records(df: pd.DataFrame, strategy: str) -> list[dict]:
    records: list[dict] = []
    for _, row in df.iterrows():
        text = str(row["abstract"])
        chunks = fixed_size_chunks(text) if strategy == "fixed" else semantic_chunks(text)
        for chunk_number, chunk_text in enumerate(chunks):
            safe_arxiv_id = re.sub(r"[^A-Za-z0-9._-]+", "_", str(row["id"]))
            records.append({
                "id": f"chunk_{safe_arxiv_id}_{strategy}_{chunk_number}",
                "arxiv_id": str(row["id"]),
                "title": str(row["title"]),
                "text": chunk_text,
                "chunk_number": int(chunk_number),
                "year": int(row["year"]),
                "category": str(row["category"]),
            })
    return records


def upload_chunks(index, records: list[dict], encoder: Specter2Encoder, label: str) -> None:
    texts = [f"{item['title']} [SEP] {item['text']}" for item in records]
    vectors = encoder.encode_documents(texts, batch_size=32, show_progress_bar=True)
    payload = []
    for item, vector in zip(records, vectors):
        metadata = {
            "arxiv_id": item["arxiv_id"],
            "title": item["title"][:500],
            "text": item["text"][:1500],
            "chunk_number": item["chunk_number"],
            "year": item["year"],
            "category": item["category"],
        }
        payload.append((item["id"], vector.tolist(), metadata))

    for batch in tqdm(list(batched(payload, UPSERT_BATCH_SIZE)), desc=f"Upsert {label}"):
        index.upsert(vectors=batch)


def run_chunk_search(index, encoder: Specter2Encoder, query: str, label: str) -> None:
    query_vector = encoder.encode_query(query)
    result = index.query(vector=query_vector.tolist(), top_k=SEARCH_TOP_K,
                         include_metadata=True, include_values=False)
    print(f"\n{label} | query={query!r}")
    if not result.matches:
        print("Немає результатів.")
        return
    for rank, match in enumerate(result.matches, start=1):
        metadata = match.metadata or {}
        excerpt = str(metadata.get("text", "")).replace("\n", " ")
        print(
            f"{rank}. {metadata.get('title')} | arXiv:{metadata.get('arxiv_id')} "
            f"| chunk={metadata.get('chunk_number')} | score={match.score:.4f}\n"
            f"   {excerpt[:260]}..."
        )


def main() -> None:
    parquet = "data/arxiv_subset.parquet"
    if not os.path.isfile(parquet):
        raise FileNotFoundError(f"Не знайдено {parquet}. Спочатку запустіть 01_prepare_data.py.")

    df = pd.read_parquet(parquet)
    longest = df.assign(_abstract_words=df["abstract"].fillna("").str.split().str.len()) \
                 .nlargest(MAX_PAPERS, "_abstract_words").drop(columns="_abstract_words") \
                 .reset_index(drop=True)

    fixed_records = make_chunk_records(longest, "fixed")
    semantic_records = make_chunk_records(longest, "semantic")
    print(f"Вибрано статей: {len(longest)}")
    print(f"Fixed-size chunks: {len(fixed_records)}")
    print(f"Semantic chunks: {len(semantic_records)}")

    pc = get_pinecone_client()
    fixed_index = ensure_pinecone_index(pc, FIXED_INDEX)
    semantic_index = ensure_pinecone_index(pc, SEMANTIC_INDEX)
    encoder = Specter2Encoder()

    upload_chunks(fixed_index, fixed_records, encoder, "fixed")
    upload_chunks(semantic_index, semantic_records, encoder, "semantic")

    test_queries = [
        "transformer architectures for language understanding",
        "methods for learning from limited labeled data",
        "neural networks for image classification",
    ]
    for query in test_queries:
        run_chunk_search(fixed_index, encoder, query, "FIXED-SIZE")
        run_chunk_search(semantic_index, encoder, query, "SEMANTIC")

    print("\nСтатистика індексів:")
    print(f"{FIXED_INDEX}: {fixed_index.describe_index_stats().total_vector_count:,} vectors")
    print(f"{SEMANTIC_INDEX}: {semantic_index.describe_index_stats().total_vector_count:,} vectors")


if __name__ == "__main__":
    main()
