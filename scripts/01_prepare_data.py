"""Create a reproducible, category-balanced arXiv subset from the Kaggle JSONL."""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any

import pandas as pd
from tqdm import tqdm

INPUT_FILE = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"

# Build a recent, topic-focused sample instead of taking the first rows of JSONL.
MIN_YEAR = 2017
TARGET_CATEGORIES = ("cs.AI", "cs.CL", "cs.CV", "cs.LG", "stat.ML")
SAMPLE_PER_CATEGORY = 2_000
RANDOM_SEED = 42


def extract_year(paper: dict[str, Any]) -> int:
    """Use the first arXiv version date, falling back to update_date."""
    try:
        versions = paper.get("versions") or []
        if versions and versions[0].get("created"):
            created = parsedate_to_datetime(versions[0]["created"])
            return int(created.year)
    except (TypeError, ValueError, IndexError, OverflowError):
        pass

    update_date = str(paper.get("update_date") or "2000-01-01")
    try:
        return datetime.strptime(update_date[:10], "%Y-%m-%d").year
    except ValueError:
        return 2000


def clean_text(value: object) -> str:
    """Normalize whitespace in title, abstract, and author fields."""
    return " ".join(str(value or "").replace("\\n", " ").split())


def format_authors(paper: dict[str, Any]) -> str:
    """Format up to ten parsed authors, with a fallback to the raw field."""
    parsed = paper.get("authors_parsed") or []
    if parsed:
        parts: list[str] = []
        for entry in parsed[:10]:
            if not isinstance(entry, (list, tuple)):
                continue
            last = str(entry[0]).strip() if len(entry) > 0 else ""
            first = str(entry[1]).strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        if parts:
            return ", ".join(parts)
    return clean_text(paper.get("authors", ""))


def make_record(paper: dict[str, Any], category: str, year: int) -> dict[str, Any] | None:
    """Convert a JSON object to the compact record stored in Parquet."""
    title = clean_text(paper.get("title"))
    abstract = clean_text(paper.get("abstract"))
    paper_id = str(paper.get("id") or "").strip()
    if not title or not abstract or not paper_id:
        return None

    return {
        "id": paper_id,
        "title": title,
        "abstract": abstract,
        "authors": format_authors(paper),
        "year": year,
        "category": category,
    }


def main() -> None:
    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(
            f"Не знайдено {INPUT_FILE}. Завантажте Kaggle-датасет і "
            "розпакуйте JSONL у корінь проєкту. Інструкція є в README.md."
        )

    rng = random.Random(RANDOM_SEED)
    quotas = {category: SAMPLE_PER_CATEGORY for category in TARGET_CATEGORIES}
    reservoirs: dict[str, list[dict[str, Any]]] = {category: [] for category in TARGET_CATEGORIES}
    eligible_counts: Counter[str] = Counter()
    valid_count = 0
    malformed_count = 0

    # Reservoir sampling gives every eligible paper in a category an equal
    # chance of entering that category's fixed-size sample, without loading
    # the complete multi-gigabyte JSONL file into memory.
    with open(INPUT_FILE, "r", encoding="utf-8") as source:
        for line in tqdm(source, desc="Переглядаємо arXiv JSONL"):
            if not line.strip():
                continue
            try:
                paper = json.loads(line)
            except json.JSONDecodeError:
                malformed_count += 1
                continue

            if not isinstance(paper, dict):
                continue

            title = clean_text(paper.get("title"))
            abstract = clean_text(paper.get("abstract"))
            paper_id = str(paper.get("id") or "").strip()
            if not title or not abstract or not paper_id:
                continue
            valid_count += 1

            categories = str(paper.get("categories") or "unknown").split()
            if not categories:
                continue

            # Use arXiv's primary category (the first category in the field).
            category = categories[0]
            if category not in quotas:
                continue

            year = extract_year(paper)
            if year < MIN_YEAR:
                continue

            eligible_counts[category] += 1
            record = make_record(paper, category, year)
            if record is None:
                continue

            bucket = reservoirs[category]
            quota = quotas[category]
            if len(bucket) < quota:
                bucket.append(record)
            else:
                # Standard reservoir replacement step, independently per category.
                replacement_index = rng.randrange(eligible_counts[category])
                if replacement_index < quota:
                    bucket[replacement_index] = record

    shortfalls = {
        category: quotas[category] - len(reservoirs[category])
        for category in TARGET_CATEGORIES
        if len(reservoirs[category]) < quotas[category]
    }
    if shortfalls:
        details = ", ".join(
            f"{category}: доступно {len(reservoirs[category])} із {quotas[category]}"
            for category in shortfalls
        )
        raise RuntimeError(
            "Не вдалося сформувати заплановану вибірку. "
            f"Недостатньо статей після {MIN_YEAR} року: {details}. "
            "Зменште SAMPLE_PER_CATEGORY або змініть список TARGET_CATEGORIES."
        )

    records = [record for category in TARGET_CATEGORIES for record in reservoirs[category]]
    # Stable row order makes paper_0, paper_1, ... reproducible between runs.
    records.sort(key=lambda item: (item["year"], item["category"], item["id"]))

    df = pd.DataFrame.from_records(records)
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_parquet(OUTPUT_FILE, index=False)

    selected_counts = df["category"].value_counts().reindex(TARGET_CATEGORIES, fill_value=0)

    print("\nПідготовку датасету завершено.")
    print(f"Мінімальний рік: {MIN_YEAR}")
    print(f"Категорії (основна категорія arXiv): {', '.join(TARGET_CATEGORIES)}")
    print(f"Ліміт на категорію: {SAMPLE_PER_CATEGORY:,}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Коректних записів JSONL переглянуто: {valid_count:,}")
    print(f"Некоректних JSON-рядків пропущено: {malformed_count:,}")

    print("\nКількість відповідних статей у вихідному файлі:")
    for category in TARGET_CATEGORIES:
        print(f"{category}: {eligible_counts[category]:,}")

    print(f"\nВідібрано статей: {len(df):,}")
    print("Вибірка за категоріями:")
    print(selected_counts.to_string())
    print("\nРозподіл за роками:")
    print(df["year"].value_counts().sort_index().to_string())
    print("\nПриклад запису:")
    print(df.iloc[0].to_dict())
    print(f"\nЗбережено: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
