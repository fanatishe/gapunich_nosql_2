"""Upload the prepared arXiv vectors and filterable metadata to Pinecone."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import VECTOR_DIM, batched, ensure_pinecone_index, get_pinecone_client

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
BATCH_SIZE = 200


def main() -> None:
    for path in (INPUT_PARQUET, INPUT_EMBEDDINGS):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Не знайдено {path}. Спочатку виконайте попередні кроки.")

    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    embeddings = np.load(INPUT_EMBEDDINGS)
    if len(df) != len(embeddings):
        raise ValueError(f"Кількість рядків ({len(df)}) не збігається з векторами ({len(embeddings)}).")
    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(f"Очікується матриця ембеддингів із {VECTOR_DIM} вимірами, отримано {embeddings.shape}.")

    pc = get_pinecone_client()
    index = ensure_pinecone_index(pc, INDEX_NAME)

    vector_rows = []
    for row_number, row in df.iterrows():
        metadata = {
            "arxiv_id": str(row["id"]),
            "title": str(row["title"])[:500],
            # Повну анотацію зберігаємо у Parquet; у Pinecone кладемо короткий фрагмент.
            "abstract": str(row["abstract"])[:500],
            "authors": str(row["authors"])[:200],
            "year": int(row["year"]),
            "category": str(row["category"]),
        }
        vector_rows.append((f"paper_{row_number}", embeddings[row_number].tolist(), metadata))

    for batch in tqdm(list(batched(vector_rows, BATCH_SIZE)), desc="Upsert у Pinecone"):
        index.upsert(vectors=batch)

    stats = index.describe_index_stats()
    print(f"\nУсього векторів в індексі '{INDEX_NAME}': {stats.total_vector_count:,}")
    print("ID відповідають рядкам DataFrame: paper_0, paper_1, ...")


if __name__ == "__main__":
    main()
