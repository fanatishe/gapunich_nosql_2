"""Create normalized SPECTER2 embeddings for title + abstract pairs."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from common import Specter2Encoder, VECTOR_DIM

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
BATCH_SIZE = 32


def main() -> None:
    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(f"Не знайдено {INPUT_FILE}. Спочатку запустіть 01_prepare_data.py.")

    df = pd.read_parquet(INPUT_FILE)
    texts = (
        df["title"].fillna("").astype(str)
        + " [SEP] "
        + df["abstract"].fillna("").astype(str)
    ).tolist()

    encoder = Specter2Encoder()
    embeddings = encoder.encode_documents(texts, batch_size=BATCH_SIZE,
                                           show_progress_bar=True)
    if embeddings.shape != (len(df), VECTOR_DIM):
        raise RuntimeError(
            f"Unexpected embedding shape {embeddings.shape}; "
            f"expected ({len(df)}, {VECTOR_DIM})."
        )

    first_norm = float(np.linalg.norm(embeddings[0]))
    print(f"\nОброблено текстів: {len(texts):,}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
    print(f"Норма першого ембеддингу: {first_norm:.6f}")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    np.save(OUTPUT_FILE, embeddings.astype(np.float32))
    print(f"Збережено ембеддинги: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
