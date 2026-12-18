"""Shared helpers for the arXiv semantic-search assignment."""
from __future__ import annotations

import os
import time
from typing import Iterable, Sequence

import numpy as np
import torch
from adapters import AutoAdapterModel
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from transformers import AutoTokenizer

MODEL_NAME = "allenai/specter2_base"
PROXIMITY_ADAPTER = "allenai/specter2"
ADHOC_QUERY_ADAPTER = "allenai/specter2_adhoc_query"
VECTOR_DIM = 768
INDEX_METRIC = "dotproduct"


def load_settings() -> None:
    """Load .env from the repository root/current working directory."""
    load_dotenv()


def get_pinecone_client() -> Pinecone:
    load_settings()
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is missing. Create a .env file in the project root."
        )
    return Pinecone(api_key=api_key)


def ensure_pinecone_index(
    pc: Pinecone,
    index_name: str,
    dimension: int = VECTOR_DIM,
    metric: str = INDEX_METRIC,
):
    """Create a serverless index if needed and return its Index handle.

    Defaults match the Pinecone Starter region. Override them in .env if your
    project uses another supported cloud/region.
    """
    names = pc.list_indexes().names()
    if index_name not in names:
        cloud = os.getenv("PINECONE_CLOUD", "aws")
        region = os.getenv("PINECONE_REGION", "us-east-1")
        print(
            f"Створюємо Pinecone index '{index_name}' "
            f"({dimension} dimensions, {metric}, {cloud}/{region})..."
        )
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
    else:
        description = pc.describe_index(index_name)
        existing_dimension = getattr(description, "dimension", None)
        existing_metric = getattr(description, "metric", None)
        if existing_dimension is not None and existing_dimension != dimension:
            raise RuntimeError(
                f"Index '{index_name}' has dimension={existing_dimension}; "
                f"expected {dimension}. Delete/recreate it or change configuration."
            )
        if existing_metric is not None and existing_metric != metric:
            raise RuntimeError(
                f"Index '{index_name}' uses metric={existing_metric}; "
                f"expected {metric}. Delete/recreate it or change configuration."
            )

    # The v4 SDK usually waits for readiness; this also handles a just-created index.
    for _ in range(60):
        description = pc.describe_index(index_name)
        status = getattr(description, "status", None)
        if status is None or getattr(status, "ready", True):
            break
        time.sleep(5)
    else:
        raise TimeoutError(f"Pinecone index '{index_name}' did not become ready.")

    return pc.Index(index_name)


class Specter2Encoder:
    """SPECTER2 encoder following AllenAI's adapter + CLS-pooling recipe.

    Scientific-paper candidates use the proximity adapter. Short natural-language
    search queries use the adhoc-query adapter. Outputs are L2-normalized so that
    dot product is equivalent to cosine similarity.
    """

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Завантажуємо {MODEL_NAME} на {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoAdapterModel.from_pretrained(MODEL_NAME)
        self.model.load_adapter(
            PROXIMITY_ADAPTER,
            source="hf",
            load_as="proximity",
            set_active=True,
        )
        self.model.load_adapter(
            ADHOC_QUERY_ADAPTER,
            source="hf",
            load_as="adhoc_query",
            set_active=False,
        )
        self.model.to(self.device)
        self.model.eval()

    def encode(
        self,
        texts: Sequence[str],
        *,
        task: str = "document",
        batch_size: int = 32,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        if task not in {"document", "query"}:
            raise ValueError("task must be 'document' or 'query'")
        adapter = "proximity" if task == "document" else "adhoc_query"
        self.model.set_active_adapters(adapter)

        if not texts:
            return np.empty((0, VECTOR_DIM), dtype=np.float32)

        batches: list[np.ndarray] = []
        starts = range(0, len(texts), batch_size)
        if show_progress_bar:
            from tqdm import tqdm
            starts = tqdm(starts, total=(len(texts) + batch_size - 1) // batch_size,
                          desc=f"SPECTER2 ({task})")

        with torch.inference_mode():
            for start in starts:
                batch_texts = list(texts[start : start + batch_size])
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                output = self.model(**encoded)
                # AllenAI's model card explicitly recommends the first-token vector.
                cls_embeddings = output.last_hidden_state[:, 0, :]
                normalized = torch.nn.functional.normalize(cls_embeddings, p=2, dim=1)
                batches.append(normalized.detach().cpu().numpy().astype(np.float32))

        return np.concatenate(batches, axis=0)

    def encode_documents(
        self, texts: Sequence[str], batch_size: int = 32, show_progress_bar: bool = True
    ) -> np.ndarray:
        return self.encode(texts, task="document", batch_size=batch_size,
                           show_progress_bar=show_progress_bar)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query], task="query", batch_size=1,
                           show_progress_bar=False)[0]


def batched(items: Sequence, batch_size: int) -> Iterable[Sequence]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]
