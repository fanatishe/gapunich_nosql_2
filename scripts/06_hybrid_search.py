"""Optional hybrid retrieval: local BM25 + Pinecone vectors + RRF."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from common import Specter2Encoder, ensure_pinecone_index, get_pinecone_client

INDEX_NAME = "arxiv-papers"
TOP_K = 10
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w.-]+", str(text).lower(), flags=re.UNICODE)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], *, rrf_k: int = RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked IDs; rank positions are 1-based."""
    scores: dict[str, float] = {}
    for ranked_list in ranked_lists:
        seen: set[str] = set()
        for rank, document_id in enumerate(ranked_list, start=1):
            if document_id in seen:
                continue
            seen.add(document_id)
            scores[document_id] = scores.get(document_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def main() -> None:
    df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)
    corpus = (df["title"].fillna("").astype(str) + " " +
              df["abstract"].fillna("").astype(str)).tolist()
    tokenized_corpus = [tokenize(text) for text in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    id_to_row = {f"paper_{idx}": idx for idx in range(len(df))}

    pc = get_pinecone_client()
    index = ensure_pinecone_index(pc, INDEX_NAME)
    encoder = Specter2Encoder()

    def bm25_search(query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
        scores = bm25.get_scores(tokenize(query))
        top_indices = np.argsort(-scores)[:top_k]
        return [(f"paper_{int(idx)}", float(scores[idx])) for idx in top_indices]

    def vector_search(query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
        query_vector = encoder.encode_query(query)
        result = index.query(vector=query_vector.tolist(), top_k=top_k,
                             include_metadata=True, include_values=False)
        return [(match.id, float(match.score)) for match in result.matches]

    def print_result(title: str, results: list[tuple[str, float]], *, rrf: bool = False) -> None:
        print(f"\n{title}")
        for rank, (doc_id, score) in enumerate(results[:5], start=1):
            row_index = id_to_row.get(doc_id)
            if row_index is None:
                continue
            row = df.iloc[row_index]
            score_name = "RRF" if rrf else "score"
            print(
                f"{rank}. [{score_name}={score:.6f}] {row['title']} "
                f"({row['category']}, {row['year']}, arXiv:{row['id']})"
            )

    queries = [
        "BERT fine-tuning",
        "Yann LeCun convolutional networks",
        "making computers understand human emotions from text",
    ]

    for query in queries:
        bm25_results = bm25_search(query, TOP_K)
        vector_results = vector_search(query, TOP_K)
        hybrid_results = reciprocal_rank_fusion(
            [[doc_id for doc_id, _ in bm25_results],
             [doc_id for doc_id, _ in vector_results]],
            rrf_k=RRF_K,
        )
        print(f"\n{'#' * 100}\nQUERY: {query}\n{'#' * 100}")
        print_result("BM25 top-5", bm25_results)
        print_result("Pinecone vector top-5", vector_results)
        print_result(f"Hybrid RRF top-5 (k={RRF_K})", hybrid_results, rrf=True)


if __name__ == "__main__":
    main()
