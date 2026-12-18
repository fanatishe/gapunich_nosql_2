"""Semantic search, metadata-filtered search, and local metric comparison."""
from __future__ import annotations

import os
from datetime import date

import numpy as np
import pandas as pd

from common import Specter2Encoder, ensure_pinecone_index, get_pinecone_client

INDEX_NAME = "arxiv-papers"
TOP_K = 5


def print_matches(matches, df: pd.DataFrame, heading: str) -> None:
    print(f"\n{'=' * 90}\n{heading}\n{'=' * 90}")
    if not matches:
        print("Немає результатів для цього запиту/фільтра.")
        return
    by_arxiv_id = df.set_index("id", drop=False)
    for rank, match in enumerate(matches, start=1):
        metadata = match.metadata or {}
        arxiv_id = str(metadata.get("arxiv_id", ""))
        full_abstract = ""
        if arxiv_id in by_arxiv_id.index:
            row = by_arxiv_id.loc[arxiv_id]
            # In case IDs are duplicated, use the first matching record.
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            full_abstract = str(row["abstract"])
        abstract = full_abstract or str(metadata.get("abstract", ""))
        print(
            f"{rank}. {metadata.get('title', '(без назви)')}\n"
            f"   arXiv: {arxiv_id} | {metadata.get('category')} | {metadata.get('year')} "
            f"| score={getattr(match, 'score', float('nan')):.4f}\n"
            f"   {abstract[:280].replace(chr(10), ' ')}...\n"
        )


def print_local_top(
    scores: np.ndarray,
    df: pd.DataFrame,
    heading: str,
    *,
    ascending: bool = False,
) -> None:
    order = np.argsort(scores) if ascending else np.argsort(-scores)
    print(f"\n{heading}")
    for rank, idx in enumerate(order[:TOP_K], start=1):
        row = df.iloc[int(idx)]
        value = float(scores[idx])
        print(f"{rank}. [{value:.6f}] {row['title']} ({row['category']}, {row['year']}, arXiv:{row['id']})")


def main() -> None:
    for path in ("data/arxiv_subset.parquet", "embeddings/embeddings.npy"):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Не знайдено {path}. Спочатку виконайте попередні кроки.")

    df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)
    embeddings = np.load("embeddings/embeddings.npy").astype(np.float32)
    if len(df) != len(embeddings):
        raise ValueError("Parquet та embeddings.npy мають різну кількість рядків.")

    pc = get_pinecone_client()
    index = ensure_pinecone_index(pc, INDEX_NAME)
    encoder = Specter2Encoder()

    query = "teaching machines to recognize objects in pictures"
    query_vector = encoder.encode_query(query)
    result = index.query(vector=query_vector.tolist(), top_k=TOP_K,
                         include_metadata=True, include_values=False)
    print_matches(result.matches, df, f"Семантичний пошук: {query!r}")

    current_year = date.today().year
    recent_filter = {
        "$and": [
            {"category": {"$eq": "cs.LG"}},
            {"year": {"$gte": current_year - 4}},
        ]
    }
    recent_query = "reinforcement learning"
    recent_vector = encoder.encode_query(recent_query)
    recent_result = index.query(vector=recent_vector.tolist(), top_k=TOP_K,
                                include_metadata=True, filter=recent_filter)
    print_matches(
        recent_result.matches, df,
        f"Фільтр A: {recent_query!r}, category=cs.LG, year >= {current_year - 4}",
    )

    older_filter = {"year": {"$lt": 2022}}
    older_query = "deep learning methods"
    older_vector = encoder.encode_query(older_query)
    older_result = index.query(vector=older_vector.tolist(), top_k=TOP_K,
                               include_metadata=True, filter=older_filter)
    print_matches(older_result.matches, df, f"Фільтр B: {older_query!r}, year < 2022")

    # Local similarity calculations use the same normalized vectors as Pinecone.
    local_query = encoder.encode_query(query).astype(np.float32)
    cosine = embeddings @ local_query
    dot_product = embeddings @ local_query
    l2_distance = np.linalg.norm(embeddings - local_query[None, :], axis=1)

    print_local_top(cosine, df, "Локальний top-5: cosine similarity (більше = краще)")
    print_local_top(dot_product, df, "Локальний top-5: dot product (більше = краще)")
    print_local_top(l2_distance, df, "Локальний top-5: L2 distance (менше = краще)", ascending=True)

    print(
        "\nПримітка: для L2-нормалізованих векторів усі три метрики задають "
        "еквівалентне ранжування (з точністю до числових похибок)."
    )


if __name__ == "__main__":
    main()
